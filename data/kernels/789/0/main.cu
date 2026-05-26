#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "loss_kernel.cu"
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
int factors = 1;
int user_count = 1;
int item_count = 1;
float *P = NULL;
cudaMalloc(&P, XSIZE*YSIZE*sizeof(float));
float *Q = NULL;
cudaMalloc(&Q, XSIZE*YSIZE*sizeof(float));
int *indptr = NULL;
cudaMalloc(&indptr, XSIZE*YSIZE*sizeof(int));
int *indices = NULL;
cudaMalloc(&indices, XSIZE*YSIZE*sizeof(int));
float *data = NULL;
cudaMalloc(&data, XSIZE*YSIZE*sizeof(float));
float *error = NULL;
cudaMalloc(&error, XSIZE*YSIZE*sizeof(float));
float *user_bias = NULL;
cudaMalloc(&user_bias, XSIZE*YSIZE*sizeof(float));
float *item_bias = NULL;
cudaMalloc(&item_bias, XSIZE*YSIZE*sizeof(float));
float global_bias = 1;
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
loss_kernel<<<gridBlock,threadBlock>>>(factors,user_count,item_count,P,Q,indptr,indices,data,error,user_bias,item_bias,global_bias);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
loss_kernel<<<gridBlock,threadBlock>>>(factors,user_count,item_count,P,Q,indptr,indices,data,error,user_bias,item_bias,global_bias);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
loss_kernel<<<gridBlock,threadBlock>>>(factors,user_count,item_count,P,Q,indptr,indices,data,error,user_bias,item_bias,global_bias);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(P);
cudaFree(Q);
cudaFree(indptr);
cudaFree(indices);
cudaFree(data);
cudaFree(error);
cudaFree(user_bias);
cudaFree(item_bias);
}
}
}