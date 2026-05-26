#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

// ── Kernel ───────────────────────────────────────────────────────────────
__global__ void matrix_mul_tiled(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K)
{
    extern __shared__ float smem[];

    int BX = blockDim.x;
    int BY = blockDim.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    float *tileA = smem;
    float *tileB = smem + BY * BX;

    int row = blockIdx.y * BY + ty;
    int col = blockIdx.x * BX + tx;

    float sum = 0.0f;
    int nTiles = (K + BX - 1) / BX;

    for (int t = 0; t < nTiles; t++) {
        int kA = t * BX + tx;
        float valA = 0.0f;
        if (row < M && kA < K) {
            valA = A[row * K + kA];
        }
        tileA[ty * BX + tx] = valA;

        for (int j = ty; j < BX; j += BY) {
            int kB = t * BX + j;
            float valB = 0.0f;
            if (kB < K && col < N) {
                valB = B[kB * N + col];
            }
            tileB[j * BX + tx] = valB;
        }

        __syncthreads();

        for (int i = 0; i < BX; i++) {
            sum += tileA[ty * BX + i] * tileB[i * BX + tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// ── Tables (unchanged) ───────────────────────────────────────────────────
int matrices_[7][2] = {
    {240,240},{496,496},{784,784},{1016,1016},
    {1232,1232},{1680,1680},{2024,2024}
};
int blocks_[5][2] = {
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
    cudaSetDevice(devIdx);
    char *p;
    int matrix_start = (argc > 1) ? (int)strtol(argv[1], &p, 10) : 0;
    int matrix_end   = (argc > 2) ? (int)strtol(argv[2], &p, 10) : 7;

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
    CHECK_CU(cuGreenCtxCreate(&victimGCtx, descVictim, cuDevice, CU_GREEN_CTX_DEFAULT_STREAM));
    CUstream victimStream;
    CHECK_CU(cuGreenCtxStreamCreate(&victimStream, victimGCtx, CU_STREAM_NON_BLOCKING, 0));
    CUdevResource verify;
    CHECK_CU(cuGreenCtxGetDevResource(victimGCtx, &verify, CU_DEV_RESOURCE_TYPE_SM));
    printf("[VICTIM] Green context active — %u SMs assigned\n", verify.sm.smCount);

    for (int matrix_idx = matrix_start; matrix_idx < matrix_end; matrix_idx++) {
        for (int block_idx = 0; block_idx < 5; block_idx++) {

            int XSIZE  = matrices_[matrix_idx][0];
            int YSIZE  = matrices_[matrix_idx][1];
            int BLOCKX = blocks_[block_idx][0];
            int BLOCKY = blocks_[block_idx][1];

            int M = XSIZE;
            int N = YSIZE;
            int K = XSIZE;

            // tileA: BLOCKY*BLOCKX + tileB: BLOCKX*BLOCKX
            size_t sharedBytes = (size_t)(BLOCKY * BLOCKX + BLOCKX * BLOCKX) * sizeof(float);

            float *A = NULL, *B = NULL, *C = NULL;
            CHECK_RT(cudaMalloc(&A, (size_t)M * K * sizeof(float)));
            CHECK_RT(cudaMalloc(&B, (size_t)K * N * sizeof(float)));
            CHECK_RT(cudaMalloc(&C, (size_t)M * N * sizeof(float)));
            CHECK_RT(cudaMemset(A, 0, (size_t)M * K * sizeof(float)));
            CHECK_RT(cudaMemset(B, 0, (size_t)K * N * sizeof(float)));

            dim3 threadBlock(BLOCKX, BLOCKY);
            dim3 gridBlock((N + BLOCKX - 1) / BLOCKX,
                           (M + BLOCKY - 1) / BLOCKY);

            cudaError_t err;
            cudaFree(0);

            matrix_mul_tiled<<<gridBlock, threadBlock, sharedBytes, victimStream>>>(
                A, B, C, M, N, K);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\n",
                       BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err));
                cudaFree(A); cudaFree(B); cudaFree(C);
                continue;
            }
            cudaStreamSynchronize(victimStream);

            for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
                matrix_mul_tiled<<<gridBlock, threadBlock, sharedBytes, victimStream>>>(
                    A, B, C, M, N, K);
                err = cudaGetLastError();
                if (err != cudaSuccess)
                    printf("[CUDA ERROR] Pre-profile launch failed (block %dx%d, matrix %dx%d): %s\n",
                           BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err));
                cudaStreamSynchronize(victimStream);
            }

            cudaProfilerStart();
            for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
                matrix_mul_tiled<<<gridBlock, threadBlock, sharedBytes, victimStream>>>(
                    A, B, C, M, N, K);
                err = cudaGetLastError();
                if (err != cudaSuccess) {
                    printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\n",
                           BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err));
                    cudaProfilerStop();
                    cudaFree(A); cudaFree(B); cudaFree(C);
                    goto next_config;
                }
                cudaStreamSynchronize(victimStream);
            }
            cudaProfilerStop();

            next_config:
            cudaFree(A);
            cudaFree(B);
            cudaFree(C);
        }
    }

    CHECK_CU(cuStreamDestroy(victimStream));
    CHECK_CU(cuGreenCtxDestroy(victimGCtx));
    return 0;
}