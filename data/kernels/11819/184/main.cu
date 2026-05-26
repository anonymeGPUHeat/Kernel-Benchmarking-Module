#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "gpu_stencil37_hack2_cp_slices.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024},{2,512},{4,256},{8,128},{16,64},{32,32},{64,16},{128,8},{256,4},{4,128},{8,64},{1024,1},{512,2}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p; int matrix_start = (argc > 1) ? strtol(argv[1], &p, 10) : 0;
int matrix_end = (argc > 2) ? strtol(argv[2], &p, 10) : 7;
for(int matrix_idx=matrix_start; matrix_idx<matrix_end; matrix_idx++){
for(int block_idx=0; block_idx<13; block_idx++){
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *dst = NULL;
cudaMalloc(&dst, XSIZE*YSIZE*sizeof(double));
double *shared_rows = NULL;
cudaMalloc(&shared_rows, XSIZE*YSIZE*sizeof(double));
double *shared_cols = NULL;
cudaMalloc(&shared_cols, XSIZE*YSIZE*sizeof(double));
double *shared_slices = NULL;
cudaMalloc(&shared_slices, XSIZE*YSIZE*sizeof(double));
int d_xpitch = 2;
int d_ypitch = 2;
int d_zpitch = 2;
int s_xpitch = 2;
int s_ypitch = 2;
int s_zpitch = 2;
int n_rows = 1;
int n_cols = 1;
int n_slices = 1;
int tile_x = XSIZE;
int tile_y = YSIZE;
int tile_z = 1;
int iXSIZE= XSIZE;
int iYSIZE= YSIZE;
while(iXSIZE%BLOCKX!=0)
{
iXSIZE++;
}
while(iYSIZE%BLOCKY!=0)
{
iYSIZE++;
}
dim3 gridBlock(iXSIZE/BLOCKX, iYSIZE/BLOCKY);
dim3 threadBlock(BLOCKX, BLOCKY);
cudaError_t err;
cudaFree(0);
gpu_stencil37_hack2_cp_slices<<<gridBlock,threadBlock>>>(dst,shared_rows,shared_cols,shared_slices,d_xpitch,d_ypitch,d_zpitch,s_xpitch,s_ypitch,s_zpitch,n_rows,n_cols,n_slices,tile_x,tile_y,tile_z);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
gpu_stencil37_hack2_cp_slices<<<gridBlock,threadBlock>>>(dst,shared_rows,shared_cols,shared_slices,d_xpitch,d_ypitch,d_zpitch,s_xpitch,s_ypitch,s_zpitch,n_rows,n_cols,n_slices,tile_x,tile_y,tile_z);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
gpu_stencil37_hack2_cp_slices<<<gridBlock,threadBlock>>>(dst,shared_rows,shared_cols,shared_slices,d_xpitch,d_ypitch,d_zpitch,s_xpitch,s_ypitch,s_zpitch,n_rows,n_cols,n_slices,tile_x,tile_y,tile_z);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(dst);
cudaFree(shared_rows);
cudaFree(shared_cols);
cudaFree(shared_slices);
}
}
}