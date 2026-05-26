#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include "Predictor.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[5][2] = {{1,1024},{4,256},{8,128},{16,64},{32,32}};

// Driver API error checking — used by green context setup
#define CHECK_CU(call) do { \
CUresult _err = (call); \
if (_err != CUDA_SUCCESS) { \
const char *_n, *_s; \
cuGetErrorName(_err, &_n); \
cuGetErrorString(_err, &_s); \
fprintf(stderr, "[CU ERROR] %s: %s at %s:%d\n", _n, _s, __FILE__, __LINE__); \
exit(EXIT_FAILURE); \
} \
} while(0)

#define CHECK_RT(call) do { \
cudaError_t _err = (call); \
if (_err != cudaSuccess) { \
fprintf(stderr, "[RT ERROR] %s at %s:%d\n", cudaGetErrorString(_err), __FILE__, __LINE__); \
exit(EXIT_FAILURE); \
} \
} while(0)
int main(int argc, char **argv) {
int devIdx = 0; // CUDA device index — always 0 on single-GPU systems
cudaSetDevice(0);
char* p;
int matrix_start = (argc > 1) ? strtol(argv[1], &p, 10) : 0;
int matrix_end   = (argc > 2) ? strtol(argv[2], &p, 10) : 7;

// --- Green context: one-time device-level setup ---
CUdevice cuDevice;
CHECK_CU(cuDeviceGet(&cuDevice, devIdx));
CUdevResource fullSMs;
CHECK_CU(cuDeviceGetDevResource(cuDevice, &fullSMs, CU_DEV_RESOURCE_TYPE_SM));
// Split: minCount=SM_SPLIT_MIN_COUNT → victim gets the larger slice (6 SMs on
// an 8-SM Orin), remainder (2 SMs) is reserved for the enemy process.
CUdevResource victimSlice, enemySlice;
unsigned int nbGroups = 1;
CHECK_CU(cuDevSmResourceSplitByCount(&victimSlice, &nbGroups, &fullSMs, &enemySlice, 0, 5));
CUdevResourceDesc descVictim;
CHECK_CU(cuDevResourceGenerateDesc(&descVictim, &victimSlice, 1));
CUgreenCtx victimGCtx;
CHECK_CU(cuGreenCtxCreate(&victimGCtx, descVictim, cuDevice, CU_GREEN_CTX_DEFAULT_STREAM));
CUstream victimStream;
CHECK_CU(cuGreenCtxStreamCreate(&victimStream, victimGCtx, CU_STREAM_NON_BLOCKING, 0));
// Verify the driver gave us the expected slice
CUdevResource verify;
CHECK_CU(cuGreenCtxGetDevResource(victimGCtx, &verify, CU_DEV_RESOURCE_TYPE_SM));
printf("[VICTIM] Green context active — %u SMs assigned\n", verify.sm.smCount);

for(int matrix_idx=matrix_start; matrix_idx<matrix_end; matrix_idx++){
for(int block_idx=0; block_idx<5; block_idx++){
int XSIZE=matrices_[matrix_idx][0], YSIZE=matrices_[matrix_idx][1];
int BLOCKX=blocks_[block_idx][0],   BLOCKY=blocks_[block_idx][1];
double TIME = 1;
double4 *p_pred = NULL;
cudaMalloc(&p_pred, XSIZE*YSIZE*sizeof(double4));
float4 *v_pred = NULL;
cudaMalloc(&v_pred, XSIZE*YSIZE*sizeof(float4));
float4 *a_pred = NULL;
cudaMalloc(&a_pred, XSIZE*YSIZE*sizeof(float4));
double4 *p_corr = NULL;
cudaMalloc(&p_corr, XSIZE*YSIZE*sizeof(double4));
double4 *v_corr = NULL;
cudaMalloc(&v_corr, XSIZE*YSIZE*sizeof(double4));
double *loc_time = NULL;
cudaMalloc(&loc_time, XSIZE*YSIZE*sizeof(double));
double4 *acc = NULL;
cudaMalloc(&acc, XSIZE*YSIZE*sizeof(double4));
double4 *acc1 = NULL;
cudaMalloc(&acc1, XSIZE*YSIZE*sizeof(double4));
double4 *acc2 = NULL;
cudaMalloc(&acc2, XSIZE*YSIZE*sizeof(double4));
double4 *acc3 = NULL;
cudaMalloc(&acc3, XSIZE*YSIZE*sizeof(double4));
int istart = 1;
int *nvec = NULL;
cudaMalloc(&nvec, XSIZE*YSIZE*sizeof(int));
int ppgpus = 1;
unsigned int N = 1;
int iXSIZE = XSIZE;
int iYSIZE = YSIZE;
while(iXSIZE % BLOCKX != 0) { iXSIZE++; }
while(iYSIZE % BLOCKY != 0) { iYSIZE++; }
dim3 gridBlock(iXSIZE/BLOCKX, iYSIZE/BLOCKY);
dim3 threadBlock(BLOCKX, BLOCKY);
cudaError_t err;
cudaFree(0);
Predictor<<<gridBlock,threadBlock,0,victimStream>>>(TIME,p_pred,v_pred,a_pred,p_corr,v_corr,loc_time,acc,acc1,acc2,acc3,istart,nvec,ppgpus,N);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaStreamSynchronize(victimStream);
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
Predictor<<<gridBlock,threadBlock,0,victimStream>>>(TIME,p_pred,v_pred,a_pred,p_corr,v_corr,loc_time,acc,acc1,acc2,acc3,istart,nvec,ppgpus,N);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaStreamSynchronize(victimStream);
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
Predictor<<<gridBlock,threadBlock,0,victimStream>>>(TIME,p_pred,v_pred,a_pred,p_corr,v_corr,loc_time,acc,acc1,acc2,acc3,istart,nvec,ppgpus,N);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaStreamSynchronize(victimStream);
}
cudaProfilerStop();
cudaFree(p_pred);
cudaFree(v_pred);
cudaFree(a_pred);
cudaFree(p_corr);
cudaFree(v_corr);
cudaFree(loc_time);
cudaFree(acc);
cudaFree(acc1);
cudaFree(acc2);
cudaFree(acc3);
cudaFree(nvec);
}
}

// --- Green context teardown ---
CHECK_CU(cuStreamDestroy(victimStream));
CHECK_CU(cuGreenCtxDestroy(victimGCtx));
}