// main_conv2d_smem.cu
// Victim kernel 2: conv2D shared-memory tiling.
// Each block loads a (BLOCKX+2*KRAD) × (BLOCKY+2*KRAD) halo patch into smem
// before accumulating, amortising global reads across all threads in the tile.
//
// Target: Orin (sm_87), 8 SMs, 1536 threads/SM, 48 KB smem/block, 2 MB L2.
//
// Compile:
//   nvcc -O2 -arch=sm_87 -I. main_conv2d_smem.cu -o victim_smem
// Usage:
//   ./victim_smem [matrix_start=0] [matrix_end=7]
//
// ── Orin shared-memory budget analysis ──────────────────────────────────────
// Available smem per block: 48 KB (49152 B) — 1 KB reserved = 47 KB usable.
// Tile footprint = (BLOCKX+2*KRAD) * (BLOCKY+2*KRAD) * 4 bytes  (KSZ=9, KRAD=4)
//
//   {1,  1024} → tile = 9    × 1032 × 4 =  37152 B  (~36 KB) ✓
//                BUT: 1×1024 block = 1 column wide → poor 2D locality,
//                halo overhead is 2/3 of all loaded rows. Kept for comparison.
//
//   {4,  256}  → tile = 12   × 264  × 4 =  12672 B  (~12 KB) ✓
//   {8,  128}  → tile = 16   × 136  × 4 =   8704 B  ( ~8 KB) ✓
//   {16, 64}   → tile = 24   × 72   × 4 =   6912 B  ( ~7 KB) ✓
//   {32, 32}   → tile = 40   × 40   × 4 =   6400 B  ( ~6 KB) ✓  ← best fit
//
// All configs fit well within 48 KB.  {32,32} is the best for smem:
//   - 1024 threads/block (fills SM thread budget: 1536 / 1024 ≈ 1.5 blocks/SM)
//   - Square tile → symmetric halo overhead
//   - 6400 B smem → 164 KB / 6400 B ≈ 25 concurrent blocks fit in SM smem pool
//     (limited instead by thread count: 1536/1024 = 1 block fully resident)
//
// Occupancy target for {32,32} on Orin:
//   Threads: 1024/block, limit 1536/SM → 1 block/SM (67% thread occupancy)
//   Registers: ~24/thread × 1024 = 24576 << 65536 limit ✓
//   Smem: 6400 B << 164 KB limit ✓  (would allow many blocks, thread-limited)
// ────────────────────────────────────────────────────────────────────────────

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <stdio.h>
#include <stdlib.h>

#define KSZ     9
#define KRAD    4

__constant__ float d_kernel[KSZ * KSZ];

// ── Kernel ────────────────────────────────────────────────────────────────────
// Dynamic shared memory: caller passes (BLOCKX+2*KRAD)*(BLOCKY+2*KRAD)*4 bytes.
// The cooperative load loop uses all threads to fill the halo region, then
// each thread performs a fully smem-resident convolution.
__global__ void conv2dsmem(
    float* input,
    float* output,
    int W, int H)
{
    // Tile dimensions from launch config
    int tileW = blockDim.x + 2 * KRAD;   // = BLOCKX + 2*KRAD
    int tileH = blockDim.y + 2 * KRAD;   // = BLOCKY + 2*KRAD

    extern __shared__ float smem[];  // tileW * tileH floats

    int tx = threadIdx.x, ty = threadIdx.y;

    // Top-left corner of this block's input patch (including halo)
    int oh_base = blockIdx.y * blockDim.y - KRAD;
    int ow_base = blockIdx.x * blockDim.x - KRAD;

    int ox = blockIdx.x * blockDim.x + tx;
    int oy = blockIdx.y * blockDim.y + ty;
    int out_idx = oy * W + ox;
    bool in_bounds = (ox < W && oy < H);

    // ── Cooperative load (once) ─────────────────────────────────────────────
    for (int r = ty; r < tileH; r += blockDim.y) {
        int ir = oh_base + r;
        bool ir_ok = (ir >= 0 && ir < H);
        int row = ir * W;
        int smem_row = r * tileW;
        for (int c = tx; c < tileW; c += blockDim.x) {
            int ic = ow_base + c;
            smem[smem_row + c] = (ir_ok && ic >= 0 && ic < W)
                                ? input[row + ic] : 0.f;
        }
    }
    __syncthreads();

    // ── Compute (reuse smem each iteration) ─────────────────────────────────
    for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 30ULL; ++ls_cat_iter_20) {
        if (in_bounds) {
            float acc = 0.f;
            for (int ky = 0; ky < KSZ; ++ky) {
                int row_base = (ty + ky) * tileW;
                int krow = ky * KSZ;
                for (int kx = 0; kx < KSZ; ++kx)
                    acc += smem[row_base + (tx + kx)]
                           * d_kernel[krow + kx];
            }
            output[out_idx] = acc;
        }
    }
}

// ── Sweep tables ─────────────────────────────────────────────────────────────
static int matrices_[7][2] = {
    {240,240},{496,496},{784,784},{1016,1016},
    {1232,1232},{1680,1680},{2024,2024}
};
static int blocks_[5][2] = {
    {1,1024},{4,256},{8,128},{16,64},{32,32}
};

#define CHECK_CU(call) do { \
    CUresult _e = (call); \
    if (_e != CUDA_SUCCESS) { \
        const char *_n, *_s; \
        cuGetErrorName(_e, &_n); cuGetErrorString(_e, &_s); \
        fprintf(stderr, "[CU ERROR] %s: %s at %s:%d\n", _n, _s, __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

#define CHECK_RT(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[RT ERROR] %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

int main(int argc, char **argv)
{
    int devIdx = 0;
    CHECK_RT(cudaSetDevice(devIdx));

    char *p;
    int matrix_start = (argc > 1) ? (int)strtol(argv[1], &p, 10) : 0;
    int matrix_end   = (argc > 2) ? (int)strtol(argv[2], &p, 10) : 7;

    // ── Green context ─────────────────────────────────────────────────────────
    CUdevice cuDevice;
    CHECK_CU(cuDeviceGet(&cuDevice, devIdx));

    CUdevResource fullSMs;
    CHECK_CU(cuDeviceGetDevResource(cuDevice, &fullSMs, CU_DEV_RESOURCE_TYPE_SM));

    CUdevResource victimSlice, enemySlice;
    unsigned int nbGroups = 1;
    CHECK_CU(cuDevSmResourceSplitByCount(
        &victimSlice, &nbGroups, &fullSMs, &enemySlice, 0, 5));

    CUdevResourceDesc descVictim;
    CHECK_CU(cuDevResourceGenerateDesc(&descVictim, &victimSlice, 1));

    CUgreenCtx victimGCtx;
    CHECK_CU(cuGreenCtxCreate(&victimGCtx, descVictim, cuDevice,
                              CU_GREEN_CTX_DEFAULT_STREAM));

    CUstream victimStream;
    CHECK_CU(cuGreenCtxStreamCreate(&victimStream, victimGCtx,
                                    CU_STREAM_NON_BLOCKING, 0));

    CUdevResource verify;
    CHECK_CU(cuGreenCtxGetDevResource(victimGCtx, &verify,
                                      CU_DEV_RESOURCE_TYPE_SM));
    printf("[VICTIM-SMEM] Green context — %u / 8 SMs\n", verify.sm.smCount);

    float h_kernel[KSZ * KSZ];
    for (int i = 0; i < KSZ * KSZ; ++i) {
        h_kernel[i] = 1.0f;
    }
    CHECK_RT(cudaMemcpyToSymbol(d_kernel, h_kernel, sizeof(h_kernel)));

    // ── Sweep ─────────────────────────────────────────────────────────────────
    for (int mi = matrix_start; mi < matrix_end; ++mi) {
        for (int bi = 0; bi < 5; ++bi) {

            int W      = matrices_[mi][0];
            int H      = matrices_[mi][1];
            int BLOCKX = blocks_[bi][0];
            int BLOCKY = blocks_[bi][1];

            int tileW = BLOCKX + 2 * KRAD;
            int tileH = BLOCKY + 2 * KRAD;
            size_t sharedBytes = (size_t)tileW * tileH * sizeof(float);

            // Guard: must not exceed Orin's 48 KB smem limit per block.
            // (47 KB usable after 1 KB reserved).
            if (sharedBytes > 47 * 1024) {
                printf("[VICTIM-SMEM] SKIP block=%dx%d: smem=%zu B > 47 KB\n",
                       BLOCKX, BLOCKY, sharedBytes);
                continue;
            }

            dim3 block(BLOCKX, BLOCKY);
            dim3 grid((W + BLOCKX - 1) / BLOCKX,
                      (H + BLOCKY - 1) / BLOCKY);

            printf("[VICTIM-SMEM] matrix=%dx%d  block=%dx%d  "
                   "tile=%dx%d  smem=%zu B  grid=%dx%d\n",
                   W, H, BLOCKX, BLOCKY, tileW, tileH, sharedBytes,
                   grid.x, grid.y);

            float *d_in = NULL, *d_out = NULL;
            CHECK_RT(cudaMalloc(&d_in,  (size_t)W * H * sizeof(float)));
            CHECK_RT(cudaMalloc(&d_out, (size_t)W * H * sizeof(float)));
            CHECK_RT(cudaMemset(d_in, 0, (size_t)W * H * sizeof(float)));

            cudaError_t err;

            // Warmup
            conv2dsmem<<<grid, block, sharedBytes, victimStream>>>(
                d_in, d_out, W, H);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("  [SKIP] warmup: %s\n", cudaGetErrorString(err));
                cudaFree(d_in); cudaFree(d_out);
                continue;
            }
            CHECK_CU(cuStreamSynchronize(victimStream));

            // Pre-profile
            conv2dsmem<<<grid, block, sharedBytes, victimStream>>>(
                d_in, d_out, W, H);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("  [SKIP] pre-profile: %s\n", cudaGetErrorString(err));
                cudaFree(d_in); cudaFree(d_out);
                continue;
            }
            CHECK_CU(cuStreamSynchronize(victimStream));

            // Profiled window
            cudaProfilerStart();
            for (int it = 0; it < 15; ++it) {
                conv2dsmem<<<grid, block, sharedBytes, victimStream>>>(
                    d_in, d_out, W, H);
                err = cudaGetLastError();
                if (err != cudaSuccess) {
                    printf("  [SKIP] iter %d: %s\n", it, cudaGetErrorString(err));
                    cudaProfilerStop();
                    cudaFree(d_in); cudaFree(d_out);
                    goto next_smem;
                }
                CHECK_CU(cuStreamSynchronize(victimStream));
            }
            cudaProfilerStop();
            printf("  [OK]\n");

            next_smem:
            cudaFree(d_in);
            cudaFree(d_out);
        }
    }

    CHECK_CU(cuStreamDestroy(victimStream));
    CHECK_CU(cuGreenCtxDestroy(victimGCtx));
    printf("[VICTIM-SMEM] Done.\n");
    return 0;
}