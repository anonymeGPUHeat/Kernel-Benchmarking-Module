#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include "gpu_find_vac.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[9][2] = {{1,1024},{4,256},{8,128},{16,64},{32,32},{4,128},{8,64},{1024,1},{512,2}};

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
for(int block_idx=0; block_idx<9; block_idx++){
int XSIZE=matrices_[matrix_idx][0], YSIZE=matrices_[matrix_idx][1];
int BLOCKX=blocks_[block_idx][0],   BLOCKY=blocks_[block_idx][1];
int num_atoms = 1;
int correlation_step = 1;
double *g_mass = NULL;
cudaMalloc(&g_mass, XSIZE*YSIZE*sizeof(double));
double *g_vx = NULL;
cudaMalloc(&g_vx, XSIZE*YSIZE*sizeof(double));
double *g_vy = NULL;
cudaMalloc(&g_vy, XSIZE*YSIZE*sizeof(double));
double *g_vz = NULL;
cudaMalloc(&g_vz, XSIZE*YSIZE*sizeof(double));
double *g_vx_all = NULL;
cudaMalloc(&g_vx_all, XSIZE*YSIZE*sizeof(double));
double *g_vy_all = NULL;
cudaMalloc(&g_vy_all, XSIZE*YSIZE*sizeof(double));
double *g_vz_all = NULL;
cudaMalloc(&g_vz_all, XSIZE*YSIZE*sizeof(double));
double *g_vac_x = NULL;
cudaMalloc(&g_vac_x, XSIZE*YSIZE*sizeof(double));
double *g_vac_y = NULL;
cudaMalloc(&g_vac_y, XSIZE*YSIZE*sizeof(double));
double *g_vac_z = NULL;
cudaMalloc(&g_vac_z, XSIZE*YSIZE*sizeof(double));
int iXSIZE = XSIZE;
int iYSIZE = YSIZE;
while(iXSIZE % BLOCKX != 0) { iXSIZE++; }
while(iYSIZE % BLOCKY != 0) { iYSIZE++; }
dim3 gridBlock(iXSIZE/BLOCKX, iYSIZE/BLOCKY);
dim3 threadBlock(BLOCKX, BLOCKY);
cudaError_t err;
cudaFree(0);
gpu_find_vac<<<gridBlock,threadBlock,0,victimStream>>>(num_atoms,correlation_step,g_mass,g_vx,g_vy,g_vz,g_vx_all,g_vy_all,g_vz_all,g_vac_x,g_vac_y,g_vac_z);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaStreamSynchronize(victimStream);
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
gpu_find_vac<<<gridBlock,threadBlock,0,victimStream>>>(num_atoms,correlation_step,g_mass,g_vx,g_vy,g_vz,g_vx_all,g_vy_all,g_vz_all,g_vac_x,g_vac_y,g_vac_z);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaStreamSynchronize(victimStream);
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
gpu_find_vac<<<gridBlock,threadBlock,0,victimStream>>>(num_atoms,correlation_step,g_mass,g_vx,g_vy,g_vz,g_vx_all,g_vy_all,g_vz_all,g_vac_x,g_vac_y,g_vac_z);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaStreamSynchronize(victimStream);
}
cudaProfilerStop();
cudaFree(g_mass);
cudaFree(g_vx);
cudaFree(g_vy);
cudaFree(g_vz);
cudaFree(g_vx_all);
cudaFree(g_vy_all);
cudaFree(g_vz_all);
cudaFree(g_vac_x);
cudaFree(g_vac_y);
cudaFree(g_vac_z);
}
}

// --- Green context teardown ---
CHECK_CU(cuStreamDestroy(victimStream));
CHECK_CU(cuGreenCtxDestroy(victimGCtx));
}