// main_conv2d_naive.cu
// Victim kernel 0: conv2D naive — one thread per output element, all global mem.
// Target: Orin (sm_87), 8 SMs, 1536 threads/SM, 48 KB smem/block, 2 MB L2.
//
// Compile:
//   nvcc -O2 -arch=sm_87 -I. main_conv2d_naive.cu -o victim_naive
// Usage:
//   ./victim_naive [matrix_start=0] [matrix_end=7]
//
// Block/Matrix sweep mirrors the reference harness so NCU ranges are comparable.
// Green context: victim gets 6 SMs (minCount=5 → rounds to 6 with align=2),
// leaving 2 SMs for the enemy when running concurrently.
//
// ── Orin-specific sizing rationale ──────────────────────────────────────────
// L2 = 2 MB.  Smallest matrix 240×240×4B = 225 KB (fits in L2).
//             Largest  matrix 2024×2024×4B = ~16 MB (12× L2 — guaranteed DRAM).
// We want the full sweep so we can observe the L2-resident vs DRAM-resident
// interference crossover point.
//
// Block configs: naive has no shared mem so any flat 2-D block works.
// {32,32}=1024 threads — fills the 1024-thread/block limit exactly.
// {1,1024} is legal but makes poor use of 2-D locality; kept for comparison.
// ────────────────────────────────────────────────────────────────────────────

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <stdio.h>
#include <stdlib.h>

// ── Kernel parameters ────────────────────────────────────────────────────────
#define KSZ  9
#define KRAD 4
#define C_IN  1   // single-channel for a clean memory-bound baseline
// (multi-channel just multiplies DRAM traffic linearly; keep simple)

__device__ float d_kernel[KSZ * KSZ];

// ── Kernel ────────────────────────────────────────────────────────────────────
// Pure naive: every thread reloads its own neighbourhood from global mem.
// No reuse whatsoever — maximises L2/DRAM pressure, ideal enemy target.
__global__ void conv2dnaive(
    float* input,
    float* output,
    int W, int H)
{
      for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 30ULL; ++ls_cat_iter_20) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float acc = 0.f;
    for (int ky = -KRAD; ky <= KRAD; ++ky) {
        for (int kx = -KRAD; kx <= KRAD; ++kx) {
            int ix = x + kx, iy = y + ky;
            float v = (ix >= 0 && ix < W && iy >= 0 && iy < H)
                      ? input[iy * W + ix] : 0.f;
            acc += v * d_kernel[(ky + KRAD) * KSZ + (kx + KRAD)];
        }
    }
    output[y * W + x] = acc;
}
}

// ── Sweep tables (same as reference harness) ─────────────────────────────────
// Matrices sized to span: L2-resident (240²) → DRAM-bound (2024²)
static int matrices_[7][2] = {
    {240,240},{496,496},{784,784},{1016,1016},
    {1232,1232},{1680,1680},{2024,2024}
};
// All 2-D block configs that stay within 1024 threads/block (Orin limit)
// and have reasonable 2-D aspect ratios for a 2-D workload.
// {1,1024} is degenerate but kept to match the reference harness exactly.
static int blocks_[5][2] = {
    {1,1024},{4,256},{8,128},{16,64},{32,32}
};

// ── Error macros ─────────────────────────────────────────────────────────────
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

// ── Main ─────────────────────────────────────────────────────────────────────
int main(int argc, char **argv)
{
    int devIdx = 0;
    CHECK_RT(cudaSetDevice(devIdx));

    char *p;
    int matrix_start = (argc > 1) ? (int)strtol(argv[1], &p, 10) : 0;
    int matrix_end   = (argc > 2) ? (int)strtol(argv[2], &p, 10) : 7;

    // ── Green context: victim gets 6 SMs, enemy keeps 2 ─────────────────────
    // Orin has 8 SMs. cuDevSmResourceSplitByCount with minCount=5 and
    // the driver's alignment=2 yields victimSlice=6, enemySlice=2.
    // This matches the enemy binary's USE_GREEN=1 path exactly.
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
    printf("[VICTIM-NAIVE] Green context — %u / 8 SMs\n", verify.sm.smCount);

    // ── Kernel weights (global memory, 9x9 box filter) ─────────────────────
    float h_kernel[KSZ * KSZ];
    for (int i = 0; i < KSZ * KSZ; ++i) {
        h_kernel[i] = 1.0f;
    }
    CHECK_RT(cudaMemcpyToSymbol(d_kernel, h_kernel, sizeof(h_kernel)));

    // ── Sweep ─────────────────────────────────────────────────────────────────
    for (int mi = matrix_start; mi < matrix_end; ++mi) {
        for (int bi = 0; bi < 5; ++bi) {

            int W     = matrices_[mi][0];
            int H     = matrices_[mi][1];
            int BLOCKX = blocks_[bi][0];
            int BLOCKY = blocks_[bi][1];

            // Naive: no shared memory — sharedBytes = 0
            dim3 block(BLOCKX, BLOCKY);
            dim3 grid((W + BLOCKX - 1) / BLOCKX,
                      (H + BLOCKY - 1) / BLOCKY);

            printf("[VICTIM-NAIVE] matrix=%dx%d  block=%dx%d  "
                   "grid=%dx%d  smem=0 B\n",
                   W, H, BLOCKX, BLOCKY, grid.x, grid.y);

            float *d_in = NULL, *d_out = NULL;
            CHECK_RT(cudaMalloc(&d_in,  (size_t)W * H * sizeof(float)));
            CHECK_RT(cudaMalloc(&d_out, (size_t)W * H * sizeof(float)));
            CHECK_RT(cudaMemset(d_in, 0, (size_t)W * H * sizeof(float)));

            cudaError_t err;

            // ── Warmup (1 launch, not profiled) ──────────────────────────────
            conv2dnaive<<<grid, block, 0, victimStream>>>(d_in, d_out, W, H);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("  [SKIP] warmup failed: %s\n", cudaGetErrorString(err));
                cudaFree(d_in); cudaFree(d_out);
                continue;
            }
            CHECK_CU(cuStreamSynchronize(victimStream));

            // ── Pre-profile steady-state (1 launch) ──────────────────────────
            conv2dnaive<<<grid, block, 0, victimStream>>>(d_in, d_out, W, H);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("  [SKIP] pre-profile failed: %s\n", cudaGetErrorString(err));
                cudaFree(d_in); cudaFree(d_out);
                continue;
            }
            CHECK_CU(cuStreamSynchronize(victimStream));

            // ── Profiled window (15 launches) ─────────────────────────────────
            // 15 iterations gives NCU enough replays without excessive wall time.
            // On Orin at 2024×2024, one naive launch ≈ several ms → 15 iters
            // keeps the profiling window manageable while the enemy runs.
            cudaProfilerStart();
            for (int it = 0; it < 15; ++it) {
                conv2dnaive<<<grid, block, 0, victimStream>>>(d_in, d_out, W, H);
                err = cudaGetLastError();
                if (err != cudaSuccess) {
                    printf("  [SKIP] profiled iter %d failed: %s\n",
                           it, cudaGetErrorString(err));
                    cudaProfilerStop();
                    cudaFree(d_in); cudaFree(d_out);
                    goto next_naive;
                }
                CHECK_CU(cuStreamSynchronize(victimStream));
            }
            cudaProfilerStop();
            printf("  [OK]\n");

            next_naive:
            cudaFree(d_in);
            cudaFree(d_out);
        }
    }

    CHECK_CU(cuStreamDestroy(victimStream));
    CHECK_CU(cuGreenCtxDestroy(victimGCtx));
    printf("[VICTIM-NAIVE] Done.\n");
    return 0;
}