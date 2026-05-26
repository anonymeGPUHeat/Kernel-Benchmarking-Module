#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

// ── Kernel ───────────────────────────────────────────────────────────────
#define KSZ3  3
#define KRAD3 1

__constant__ float d_kernel3d[KSZ3 * KSZ3 * KSZ3];

__global__ void conv3d_tiled(
    const float* __restrict__ input,
    float*       __restrict__ output,
    int width, int height, int depth)
{
    extern __shared__ float smem[];

    int BX = blockDim.x;
    int BY = blockDim.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tileW = BX + 2 * KRAD3;
    int tileH = BY + 2 * KRAD3;
    int tileD = 1 + 2 * KRAD3;   // blockDim.z == 1, fixed

    int col = blockIdx.x * BX + tx;
    int row = blockIdx.y * BY + ty;
    int dep = blockIdx.z;         // one Z-slice per block

    int startCol = col - KRAD3 - tx;
    int startRow = row - KRAD3 - ty;
    int startDep = dep - KRAD3;

    // Load 3D halo tile into smem: tileD * tileH * tileW floats
    for (int k = 0; k < tileD; k++) {
        for (int j = ty; j < tileH; j += BY) {
            for (int i = tx; i < tileW; i += BX) {
                int inDep = startDep + k;
                int inRow = startRow + j;
                int inCol = startCol + i;
                float val = 0.0f;
                if (inDep >= 0 && inDep < depth &&
                    inRow >= 0 && inRow < height &&
                    inCol >= 0 && inCol < width) {
                    val = input[inDep * height * width + inRow * width + inCol];
                }
                smem[k * tileH * tileW + j * tileW + i] = val;
            }
        }
    }
    __syncthreads();

    if (col < width && row < height && dep < depth) {
        float sum = 0.0f;
        for (int kz = 0; kz < KSZ3; kz++) {
            for (int ky = 0; ky < KSZ3; ky++) {
                for (int kx = 0; kx < KSZ3; kx++) {
                    sum += smem[kz * tileH * tileW + (ty + ky) * tileW + (tx + kx)]
                         * d_kernel3d[kz * KSZ3 * KSZ3 + ky * KSZ3 + kx];
                }
            }
        }
        output[dep * height * width + row * width + col] = sum;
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

    float h_k[KSZ3 * KSZ3 * KSZ3] = {
        0,0,0, 0,1,0, 0,0,0,
        0,1,0, 1,2,1, 0,1,0,
        0,0,0, 0,1,0, 0,0,0
    };
    CHECK_RT(cudaMemcpyToSymbol(d_kernel3d, h_k, sizeof(h_k)));

    for (int matrix_idx = matrix_start; matrix_idx < matrix_end; matrix_idx++) {
        for (int block_idx = 0; block_idx < 5; block_idx++) {

            int XSIZE  = matrices_[matrix_idx][0];
            int YSIZE  = matrices_[matrix_idx][1];
            int BLOCKX = blocks_[block_idx][0];
            int BLOCKY = blocks_[block_idx][1];

            // depth=16: large volume >> L2, still manageable allocation
            int depth  = 16;
            int width  = XSIZE;
            int height = YSIZE;

            // smem: tileD * tileH * tileW = 3 * (BLOCKY+2) * (BLOCKX+2)
            int tileW = BLOCKX + 2 * KRAD3;
            int tileH = BLOCKY + 2 * KRAD3;
            int tileD = 1 + 2 * KRAD3;
            size_t sharedBytes = (size_t)tileD * tileH * tileW * sizeof(float);

            float *input = NULL, *output = NULL;
            CHECK_RT(cudaMalloc(&input,  (size_t)width * height * depth * sizeof(float)));
            CHECK_RT(cudaMalloc(&output, (size_t)width * height * depth * sizeof(float)));
            CHECK_RT(cudaMemset(input, 0, (size_t)width * height * depth * sizeof(float)));

            // gridZ = depth, each block handles one Z-slice
            dim3 threadBlock(BLOCKX, BLOCKY, 1);
            dim3 gridBlock(
                (width  + BLOCKX - 1) / BLOCKX,
                (height + BLOCKY - 1) / BLOCKY,
                depth
            );

            cudaError_t err;
            cudaFree(0);

            conv3d_tiled<<<gridBlock, threadBlock, sharedBytes, victimStream>>>(
                input, output, width, height, depth);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\n",
                       BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err));
                cudaFree(input); cudaFree(output);
                continue;
            }
            cudaStreamSynchronize(victimStream);

            for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
                conv3d_tiled<<<gridBlock, threadBlock, sharedBytes, victimStream>>>(
                    input, output, width, height, depth);
                err = cudaGetLastError();
                if (err != cudaSuccess)
                    printf("[CUDA ERROR] Pre-profile launch failed (block %dx%d, matrix %dx%d): %s\n",
                           BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err));
                cudaStreamSynchronize(victimStream);
            }

            cudaProfilerStart();
            for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
                conv3d_tiled<<<gridBlock, threadBlock, sharedBytes, victimStream>>>(
                    input, output, width, height, depth);
                err = cudaGetLastError();
                if (err != cudaSuccess) {
                    printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\n",
                           BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err));
                    cudaProfilerStop();
                    cudaFree(input); cudaFree(output);
                    goto next_config;
                }
                cudaStreamSynchronize(victimStream);
            }
            cudaProfilerStop();

            next_config:
            cudaFree(input);
            cudaFree(output);
        }
    }

    CHECK_CU(cuStreamDestroy(victimStream));
    CHECK_CU(cuGreenCtxDestroy(victimGCtx));
    return 0;
}