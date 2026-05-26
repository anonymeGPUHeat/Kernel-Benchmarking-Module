// main_fma_chain.cu
// Victim kernel 3: FMA chain - compute-heavy per-element workload.
//
// Target: Orin (sm_87), 8 SMs, 1536 threads/SM, 48 KB smem/block, 2 MB L2.
//
// Compile:
//   nvcc -O2 -arch=sm_87 -I. main_fma_chain.cu -o victim_fma_chain
// Usage:
//   ./victim_fma_chain [n_start=0] [n_end=7]
//
// Sweep sizes match the conv2d element counts: 240^2 to 2024^2.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <stdio.h>
#include <stdlib.h>

#include "fma_chain.cu"

// ---- Sweep tables -----------------------------------------------------------
static int lengths_[7] = {
    240 * 240,
    496 * 496,
    784 * 784,
    1016 * 1016,
    1232 * 1232,
    1680 * 1680,
    2024 * 2024
};

static int blocks_[5][2] = {
    {1,1024},{4,256},{8,128},{16,64},{32,32}
};

// ---- Error macros -----------------------------------------------------------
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
    int n_start = (argc > 1) ? (int)strtol(argv[1], &p, 10) : 0;
    int n_end   = (argc > 2) ? (int)strtol(argv[2], &p, 10) : 7;

    // ---- Green context: victim=6 SMs, enemy=2 SMs ---------------------------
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
    printf("[VICTIM-FMA] Green context - %u / 8 SMs\n", verify.sm.smCount);

    // ---- Sweep ---------------------------------------------------------------
    for (int ni = n_start; ni < n_end; ++ni) {
        for (int bi = 0; bi < 5; ++bi) {

                 int N = lengths_[ni];
                 int BLOCKX = blocks_[bi][0];
                 int BLOCKY = blocks_[bi][1];
                 int threads_per_block = BLOCKX * BLOCKY;
                 int grid_x = (N + threads_per_block - 1) / threads_per_block;

                 dim3 block(BLOCKX, BLOCKY);
                 dim3 grid(grid_x);

                 printf("[VICTIM-FMA] N=%d  block=%dx%d  threads=%d  grid=%d\n",
                     N, BLOCKX, BLOCKY, threads_per_block, grid_x);

            float *d_in = NULL, *d_out = NULL;
            size_t bytes = (size_t)N * sizeof(float);
            CHECK_RT(cudaMalloc(&d_in, bytes));
            CHECK_RT(cudaMalloc(&d_out, bytes));
            CHECK_RT(cudaMemset(d_in, 0, bytes));

            cudaError_t err;

            // Warmup
            fma_chain<<<grid, block, 0, victimStream>>>(d_out, d_in, N);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("  [SKIP] warmup: %s\n", cudaGetErrorString(err));
                cudaFree(d_in); cudaFree(d_out);
                continue;
            }
            CHECK_CU(cuStreamSynchronize(victimStream));

            // Pre-profile
            fma_chain<<<grid, block, 0, victimStream>>>(d_out, d_in, N);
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
                fma_chain<<<grid, block, 0, victimStream>>>(d_out, d_in, N);
                err = cudaGetLastError();
                if (err != cudaSuccess) {
                    printf("  [SKIP] iter %d: %s\n", it, cudaGetErrorString(err));
                    cudaProfilerStop();
                    cudaFree(d_in); cudaFree(d_out);
                    goto next_fma;
                }
                CHECK_CU(cuStreamSynchronize(victimStream));
            }
            cudaProfilerStop();
            printf("  [OK]\n");

            next_fma:
            cudaFree(d_in);
            cudaFree(d_out);
        }
    }

    CHECK_CU(cuStreamDestroy(victimStream));
    CHECK_CU(cuGreenCtxDestroy(victimGCtx));
    printf("[VICTIM-FMA] Done.\n");
    return 0;
}
