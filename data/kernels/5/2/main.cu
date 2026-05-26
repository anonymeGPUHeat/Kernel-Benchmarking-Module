// main_conv2d_tiled.cu
// Victim kernel 1: conv2D register-tiled — each thread computes REG_TILE=4
// consecutive output columns, reusing the same weight value across all 4 loads.
// No shared memory: increased arithmetic intensity over naive, still L2/DRAM bound.
//
// Target: Orin (sm_87), 8 SMs, 1536 threads/SM, 48 KB smem/block, 2 MB L2.
//
// Compile:
//   nvcc -O2 -arch=sm_87 -I. main_conv2d_tiled.cu -o victim_tiled
// Usage:
//   ./victim_tiled [matrix_start=0] [matrix_end=7] [n_iters=20]
//
// ── Internal loop design ─────────────────────────────────────────────────────
// n_iters is passed as a runtime kernel argument — the compiler cannot see its
// value at compile time, so it cannot unroll or hoist the outer loop.
// No #pragma unroll anywhere in the file. The 3×3 inner loops are small enough
// that nvcc at -O2 will unroll them on its own without exceeding the register
// budget, but we do not force it.
//
// Bounds check and index computation are OUTSIDE the iteration loop:
//   - OOB threads exit before entering the loop (no wasted iterations)
//   - x_base / y are computed once and reused across all n_iters passes
//
// ── Register pressure (sm_87) ────────────────────────────────────────────────
// Loop-invariant: x_base, y, W, H, n_iters           →  5
// Loop counters:  iter, ky, kx                        →  3
// Per-row:        iy, row, iy_ok                      →  3
// Per-cell:       ix0-ix3, wv                         →  5
// Accumulators:   acc0-acc3                            →  4
// Write phase:    row_out (reuses row slot)            →  1
//                                                    ────
//                                              total ~20 regs/thread
//
// Budget: 65536 regs / 1024 threads = 64 regs/thread  →  3× headroom, safe.
// ─────────────────────────────────────────────────────────────────────────────

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <stdio.h>
#include <stdlib.h>

#define KSZ      3
#define KRAD     1
#define REG_TILE 4

__constant__ float d_kernel[KSZ * KSZ];

// ── Kernel ────────────────────────────────────────────────────────────────────
__global__ void conv2dtiled(
    const float* input,
    float*       output,
    int W, int H, int n_iters)
{
    // Index computation and OOB guard — executed once, outside the loop.
    int x_base = (blockIdx.x * blockDim.x + threadIdx.x) * REG_TILE;
    int y      =  blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= H) return;

    // Outer iteration loop. n_iters is a runtime value — compiler cannot
    // unroll this. Each iteration is one full convolution pass over the
    // same output tile, keeping memory access pattern identical to the
    // single-pass version.
    for (int iter = 0; iter < n_iters; ++iter) {

        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

        for (int ky = -KRAD; ky <= KRAD; ++ky) {
            int  iy    = y + ky;
            int  row   = iy * W;
            bool iy_ok = (iy >= 0 && iy < H);

            for (int kx = -KRAD; kx <= KRAD; ++kx) {
                float wv = d_kernel[(ky + KRAD) * KSZ + (kx + KRAD)];

                int ix0 = x_base + 0 + kx;
                int ix1 = x_base + 1 + kx;
                int ix2 = x_base + 2 + kx;
                int ix3 = x_base + 3 + kx;

                acc0 += wv * (iy_ok && ix0 >= 0 && ix0 < W ? input[row + ix0] : 0.f);
                acc1 += wv * (iy_ok && ix1 >= 0 && ix1 < W ? input[row + ix1] : 0.f);
                acc2 += wv * (iy_ok && ix2 >= 0 && ix2 < W ? input[row + ix2] : 0.f);
                acc3 += wv * (iy_ok && ix3 >= 0 && ix3 < W ? input[row + ix3] : 0.f);
            }
        }

        int row_out = y * W;
        if (x_base + 0 < W) output[row_out + x_base + 0] = acc0;
        if (x_base + 1 < W) output[row_out + x_base + 1] = acc1;
        if (x_base + 2 < W) output[row_out + x_base + 2] = acc2;
        if (x_base + 3 < W) output[row_out + x_base + 3] = acc3;
    }
}

// ── Sweep tables ──────────────────────────────────────────────────────────────
static int matrices_[7][2] = {
    {240,240},{496,496},{784,784},{1016,1016},
    {1232,1232},{1680,1680},{2024,2024}
};
static int blocks_[5][2] = {
    {1,1024},{4,256},{8,128},{16,64},{32,32}
};

// ── Error macros ──────────────────────────────────────────────────────────────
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

// ── Main ──────────────────────────────────────────────────────────────────────
int main(int argc, char **argv)
{
    int devIdx = 0;
    CHECK_RT(cudaSetDevice(devIdx));

    char *endp;
    int matrix_start = (argc > 1) ? (int)strtol(argv[1], &endp, 10) : 0;
    int matrix_end   = (argc > 2) ? (int)strtol(argv[2], &endp, 10) : 7;
    int n_iters      = (argc > 3) ? (int)strtol(argv[3], &endp, 10) : 20;

    // ── Green context: victim=6 SMs, enemy=2 SMs ─────────────────────────────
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
    printf("[VICTIM-TILED] Green context : %u / 8 SMs\n", verify.sm.smCount);
    printf("[VICTIM-TILED] n_iters       : %d\n", n_iters);

    float h_kernel[KSZ * KSZ] = {
         0.f, -1.f,  0.f,
        -1.f,  5.f, -1.f,
         0.f, -1.f,  0.f
    };
    CHECK_RT(cudaMemcpyToSymbol(d_kernel, h_kernel, sizeof(h_kernel)));

    // ── Matrix × block sweep ──────────────────────────────────────────────────
    for (int mi = matrix_start; mi < matrix_end; ++mi) {
        for (int bi = 0; bi < 5; ++bi) {

            int W      = matrices_[mi][0];
            int H      = matrices_[mi][1];
            int BLOCKX = blocks_[bi][0];
            int BLOCKY = blocks_[bi][1];

            dim3 block(BLOCKX, BLOCKY);
            dim3 grid(
                (W / REG_TILE + BLOCKX - 1) / BLOCKX,
                (H + BLOCKY - 1) / BLOCKY
            );

            printf("[VICTIM-TILED] matrix=%dx%d  block=%dx%d  "
                   "eff_tile_w=%d  grid=%dx%d\n",
                   W, H, BLOCKX, BLOCKY, BLOCKX * REG_TILE, grid.x, grid.y);

            float *d_in = NULL, *d_out = NULL;
            CHECK_RT(cudaMalloc(&d_in,  (size_t)W * H * sizeof(float)));
            CHECK_RT(cudaMalloc(&d_out, (size_t)W * H * sizeof(float)));
            CHECK_RT(cudaMemset(d_in, 0, (size_t)W * H * sizeof(float)));

            cudaError_t err;

            // Warmup: n_iters=1 — just validates the launch config is legal
            // before committing to the full sweep.
            conv2dtiled<<<grid, block, 0, victimStream>>>(d_in, d_out, W, H, 1);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("  [SKIP] warmup: %s\n", cudaGetErrorString(err));
                cudaFree(d_in); cudaFree(d_out);
                continue;
            }
            CHECK_CU(cuStreamSynchronize(victimStream));

            // Pre-profile: one full launch to warm up caches and reach
            // steady-state before NCU starts collecting counters.
            conv2dtiled<<<grid, block, 0, victimStream>>>(d_in, d_out, W, H, n_iters);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("  [SKIP] pre-profile: %s\n", cudaGetErrorString(err));
                cudaFree(d_in); cudaFree(d_out);
                continue;
            }
            CHECK_CU(cuStreamSynchronize(victimStream));

            // Profiled window: 15 launches × n_iters internal iterations.
            // Each launch is long enough for the concurrent enemy to reach
            // steady-state DRAM pressure before the victim's first sync point.
            cudaProfilerStart();
            for (int it = 0; it < 15; ++it) {
                conv2dtiled<<<grid, block, 0, victimStream>>>(d_in, d_out, W, H, n_iters);
                err = cudaGetLastError();
                if (err != cudaSuccess) {
                    printf("  [SKIP] profiled iter %d: %s\n", it,
                           cudaGetErrorString(err));
                    cudaProfilerStop();
                    cudaFree(d_in); cudaFree(d_out);
                    goto next_tiled;
                }
                CHECK_CU(cuStreamSynchronize(victimStream));
            }
            cudaProfilerStop();
            printf("  [OK]\n");

            next_tiled:
            cudaFree(d_in);
            cudaFree(d_out);
        }
    }

    CHECK_CU(cuStreamDestroy(victimStream));
    CHECK_CU(cuGreenCtxDestroy(victimGCtx));
    printf("[VICTIM-TILED] Done.\n");
    return 0;
}