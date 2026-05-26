#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <stdio.h>
#include <stdlib.h>

__global__ __launch_bounds__(1024)
void arith(const float* __restrict__ input,float* __restrict__ output,int N, int nr_iters, int n_outer)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float x  = input[i];
    float half_neg = -0.5f * x;
    for (int outer = 0; outer < n_outer; ++outer) {
        float y = __frsqrt_rn(x);
        for (int k = 0; k < nr_iters; ++k) {
            float t = y * y;
            t = fmaf(half_neg, t, 1.5f);
            y = y * t;
        }
        output[i] = y;
    }
}

static int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
static const char* size_labels_[7] = {"240x240  ( 225KB, L2)","496x496  ( 963KB, L2~)","784x784  ( 2.4MB, >L2)","1016x1016(  4MB)","1232x1232( 5.8MB)","1680x1680(10.8MB)","2024x2024(15.6MB, DRAM)"};
static int blocks_[5][2] = {{1,1024},{4,256},{8,128},{16,64},{32,32}};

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
    char *endp;
    int matrix_start = (argc > 1) ? (int)strtol(argv[1], &endp, 10) : 0;
    int matrix_end   = (argc > 2) ? (int)strtol(argv[2], &endp, 10) : 7;
    // nr_iters controls arithmetic intensity (FMAs per element per outer iter)
    // n_outer  controls kernel duration (default 20 to match other victims)
    int nr_iters  = (argc > 3) ? (int)strtol(argv[3], &endp, 10) : 8;
    int n_outer   = (argc > 4) ? (int)strtol(argv[4], &endp, 10) : 10;
    CUdevice cuDevice;
    CHECK_CU(cuDeviceGet(&cuDevice, devIdx));
    CUdevResource fullSMs;
    CHECK_CU(cuDeviceGetDevResource(cuDevice, &fullSMs, CU_DEV_RESOURCE_TYPE_SM));
    CUdevResource victimSlice, enemySlice;
    unsigned int nbGroups = 1;
    CHECK_CU(cuDevSmResourceSplitByCount(&victimSlice, &nbGroups, &fullSMs, &enemySlice, 0, 5));
    CUdevResourceDesc descVictim;
    CHECK_CU(cuDevResourceGenerateDesc(&descVictim, &victimSlice, 1));
    CUgreenCtx victimGCtx;
    CHECK_CU(cuGreenCtxCreate(&victimGCtx, descVictim, cuDevice, CU_GREEN_CTX_DEFAULT_STREAM));
    CUstream victimStream;
    CHECK_CU(cuGreenCtxStreamCreate(&victimStream, victimGCtx,CU_STREAM_NON_BLOCKING, 0));
    CUdevResource verify;
    CHECK_CU(cuGreenCtxGetDevResource(victimGCtx, &verify, CU_DEV_RESOURCE_TYPE_SM));
    printf("[VICTIM-RSQRT] Green context : %u / 8 SMs\n", verify.sm.smCount);
    printf("[VICTIM-RSQRT] nr_iters  : %d  (NR steps per outer iter)\n", nr_iters);
    printf("[VICTIM-RSQRT] n_outer   : %d  (outer loop, kernel duration)\n", n_outer);
    printf("[VICTIM-RSQRT] PTX kernels   : 1  (no templates, no pragma unroll)\n\n");
    const int block_count = (int)(sizeof(blocks_) / sizeof(blocks_[0]));
    for (int matrix_idx = matrix_start; matrix_idx < matrix_end; ++matrix_idx) {
        int XSIZE = matrices_[matrix_idx][0];
        int YSIZE = matrices_[matrix_idx][1];
        int N = XSIZE * YSIZE;
        float mem_MB = (float)N * sizeof(float) / 1e6f;
        float ai = 3.f * (nr_iters + 1) / 8.f;
        for (int block_idx = 0; block_idx < block_count; ++block_idx) {
            int BLOCKX = blocks_[block_idx][0];
            int BLOCKY = blocks_[block_idx][1];
            int BLOCK = BLOCKX * BLOCKY;
            printf("[VICTIM-RSQRT] %-24s  N=%7d  mem=%.2f MB  "
                   "AI=%.2f FLOP/B  block=%dx%d\n",
                   size_labels_[matrix_idx], N, mem_MB, ai, BLOCKX, BLOCKY);
            float *d_in = NULL, *d_out = NULL;
            CHECK_RT(cudaMalloc(&d_in,  (size_t)N * sizeof(float)));
            CHECK_RT(cudaMalloc(&d_out, (size_t)N * sizeof(float)));
            {
                float *h = (float*)malloc((size_t)N * sizeof(float));
                for (int k = 0; k < N; ++k)
                    h[k] = 1.0f + (float)(k % 1024) * 0.001f;
                CHECK_RT(cudaMemcpy(d_in, h, (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
                free(h);
            }
            dim3 block(BLOCK);
            dim3 grid((N + BLOCK - 1) / BLOCK);
            cudaError_t err;
            arith<<<grid, block, 0, victimStream>>>(d_in, d_out, N, nr_iters, n_outer);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("  [SKIP] warmup (block %dx%d, matrix %dx%d): %s\n",
                       BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err));
                cudaFree(d_in); cudaFree(d_out);
                continue;
            }
            CHECK_CU(cuStreamSynchronize(victimStream));
            arith<<<grid, block, 0, victimStream>>>(d_in, d_out, N, nr_iters, n_outer);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("  [SKIP] pre-profile (block %dx%d, matrix %dx%d): %s\n",
                       BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err));
                cudaFree(d_in); cudaFree(d_out);
                continue;
            }
            CHECK_CU(cuStreamSynchronize(victimStream));
            cudaProfilerStart();
            for (int it = 0; it < 15; ++it) {
                arith<<<grid, block, 0, victimStream>>>(d_in, d_out, N, nr_iters, n_outer);
                err = cudaGetLastError();
                if (err != cudaSuccess) {
                    printf("  [SKIP] iter %d (block %dx%d, matrix %dx%d): %s\n",
                           it, BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err));
                    cudaProfilerStop();
                    goto next_block;
                }
                CHECK_CU(cuStreamSynchronize(victimStream));
            }
            cudaProfilerStop();
            printf("  [OK]\n\n");
            next_block:
            cudaFree(d_in);
            cudaFree(d_out);
        }
    }
    CHECK_CU(cuStreamDestroy(victimStream));
    CHECK_CU(cuGreenCtxDestroy(victimGCtx));
    printf("[VICTIM-RSQRT] Done.\n");
    return 0;
}