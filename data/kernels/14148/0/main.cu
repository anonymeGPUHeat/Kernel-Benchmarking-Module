#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "gpu_mvprod.cu"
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
double *x = NULL;
cudaMalloc(&x, XSIZE*YSIZE*sizeof(double));
double *y = NULL;
cudaMalloc(&y, XSIZE*YSIZE*sizeof(double));
double alpha = 2;
int NumUp = 1;
int NumDown = 1;
int dim = 2;
double *Umat = NULL;
cudaMalloc(&Umat, XSIZE*YSIZE*sizeof(double));
double *Down_data = NULL;
cudaMalloc(&Down_data, XSIZE*YSIZE*sizeof(double));
unsigned int *Down_ind = NULL;
cudaMalloc(&Down_ind, XSIZE*YSIZE*sizeof(unsigned int));
int size_Down = XSIZE*YSIZE;
double *Up_data = NULL;
cudaMalloc(&Up_data, XSIZE*YSIZE*sizeof(double));
unsigned int *Up_ind = NULL;
cudaMalloc(&Up_ind, XSIZE*YSIZE*sizeof(unsigned int));
int size_Up = XSIZE*YSIZE;
int rows_shared = 1;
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
gpu_mvprod<<<gridBlock,threadBlock>>>(x,y,alpha,NumUp,NumDown,dim,Umat,Down_data,Down_ind,size_Down,Up_data,Up_ind,size_Up,rows_shared);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
gpu_mvprod<<<gridBlock,threadBlock>>>(x,y,alpha,NumUp,NumDown,dim,Umat,Down_data,Down_ind,size_Down,Up_data,Up_ind,size_Up,rows_shared);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
gpu_mvprod<<<gridBlock,threadBlock>>>(x,y,alpha,NumUp,NumDown,dim,Umat,Down_data,Down_ind,size_Down,Up_data,Up_ind,size_Up,rows_shared);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(x);
cudaFree(y);
cudaFree(Umat);
cudaFree(Down_data);
cudaFree(Down_ind);
cudaFree(Up_data);
cudaFree(Up_ind);
}
}
}