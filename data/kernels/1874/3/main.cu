#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "laxWendroffStep.cu"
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
int nbrOfGrids = 1;
double *d_u1 = NULL;
cudaMalloc(&d_u1, XSIZE*YSIZE*sizeof(double));
double *d_u2 = NULL;
cudaMalloc(&d_u2, XSIZE*YSIZE*sizeof(double));
double *d_u3 = NULL;
cudaMalloc(&d_u3, XSIZE*YSIZE*sizeof(double));
double *d_u1Temp = NULL;
cudaMalloc(&d_u1Temp, XSIZE*YSIZE*sizeof(double));
double *d_u2Temp = NULL;
cudaMalloc(&d_u2Temp, XSIZE*YSIZE*sizeof(double));
double *d_u3Temp = NULL;
cudaMalloc(&d_u3Temp, XSIZE*YSIZE*sizeof(double));
double *d_f1 = NULL;
cudaMalloc(&d_f1, XSIZE*YSIZE*sizeof(double));
double *d_f2 = NULL;
cudaMalloc(&d_f2, XSIZE*YSIZE*sizeof(double));
double *d_f3 = NULL;
cudaMalloc(&d_f3, XSIZE*YSIZE*sizeof(double));
double *d_tau = NULL;
cudaMalloc(&d_tau, XSIZE*YSIZE*sizeof(double));
double *d_h = NULL;
cudaMalloc(&d_h, XSIZE*YSIZE*sizeof(double));
double *d_gama = NULL;
cudaMalloc(&d_gama, XSIZE*YSIZE*sizeof(double));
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
laxWendroffStep<<<gridBlock,threadBlock>>>(nbrOfGrids,d_u1,d_u2,d_u3,d_u1Temp,d_u2Temp,d_u3Temp,d_f1,d_f2,d_f3,d_tau,d_h,d_gama);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
laxWendroffStep<<<gridBlock,threadBlock>>>(nbrOfGrids,d_u1,d_u2,d_u3,d_u1Temp,d_u2Temp,d_u3Temp,d_f1,d_f2,d_f3,d_tau,d_h,d_gama);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
laxWendroffStep<<<gridBlock,threadBlock>>>(nbrOfGrids,d_u1,d_u2,d_u3,d_u1Temp,d_u2Temp,d_u3Temp,d_f1,d_f2,d_f3,d_tau,d_h,d_gama);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(d_u1);
cudaFree(d_u2);
cudaFree(d_u3);
cudaFree(d_u1Temp);
cudaFree(d_u2Temp);
cudaFree(d_u3Temp);
cudaFree(d_f1);
cudaFree(d_f2);
cudaFree(d_f3);
cudaFree(d_tau);
cudaFree(d_h);
cudaFree(d_gama);
}
}
}