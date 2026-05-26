#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "hist_remap2_kernel.cu"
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
float *I = NULL;
cudaMalloc(&I, XSIZE*YSIZE*sizeof(float));
int nI = 1;
float *mI = NULL;
cudaMalloc(&mI, XSIZE*YSIZE*sizeof(float));
float *histJ = NULL;
cudaMalloc(&histJ, XSIZE*YSIZE*sizeof(float));
float *cumJ = NULL;
cudaMalloc(&cumJ, XSIZE*YSIZE*sizeof(float));
float *_minJ = NULL;
cudaMalloc(&_minJ, XSIZE*YSIZE*sizeof(float));
float *_maxJ = NULL;
cudaMalloc(&_maxJ, XSIZE*YSIZE*sizeof(float));
int nbins = 1;
float *_sortI = NULL;
cudaMalloc(&_sortI, XSIZE*YSIZE*sizeof(float));
int *_idxI = NULL;
cudaMalloc(&_idxI, XSIZE*YSIZE*sizeof(int));
float *R = NULL;
cudaMalloc(&R, XSIZE*YSIZE*sizeof(float));
int c = 2;
int h = YSIZE;
int w = XSIZE;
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
hist_remap2_kernel<<<gridBlock,threadBlock>>>(I,nI,mI,histJ,cumJ,_minJ,_maxJ,nbins,_sortI,_idxI,R,c,h,w);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
hist_remap2_kernel<<<gridBlock,threadBlock>>>(I,nI,mI,histJ,cumJ,_minJ,_maxJ,nbins,_sortI,_idxI,R,c,h,w);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
hist_remap2_kernel<<<gridBlock,threadBlock>>>(I,nI,mI,histJ,cumJ,_minJ,_maxJ,nbins,_sortI,_idxI,R,c,h,w);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(I);
cudaFree(mI);
cudaFree(histJ);
cudaFree(cumJ);
cudaFree(_minJ);
cudaFree(_maxJ);
cudaFree(_sortI);
cudaFree(_idxI);
cudaFree(R);
}
}
}