#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_stencil.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *new_data = NULL;
cudaMalloc(&new_data, XSIZE*YSIZE*sizeof(float));
float *data = NULL;
cudaMalloc(&data, XSIZE*YSIZE*sizeof(float));
float *param_a = NULL;
cudaMalloc(&param_a, XSIZE*YSIZE*sizeof(float));
float *param_b = NULL;
cudaMalloc(&param_b, XSIZE*YSIZE*sizeof(float));
float *param_c = NULL;
cudaMalloc(&param_c, XSIZE*YSIZE*sizeof(float));
float *param_wrk = NULL;
cudaMalloc(&param_wrk, XSIZE*YSIZE*sizeof(float));
float *param_bnd = NULL;
cudaMalloc(&param_bnd, XSIZE*YSIZE*sizeof(float));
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
cudaFree(0);
kernel_stencil<<<gridBlock,threadBlock>>>(new_data,data,param_a,param_b,param_c,param_wrk,param_bnd);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_stencil<<<gridBlock,threadBlock>>>(new_data,data,param_a,param_b,param_c,param_wrk,param_bnd);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_stencil<<<gridBlock,threadBlock>>>(new_data,data,param_a,param_b,param_c,param_wrk,param_bnd);
cudaDeviceSynchronize();
}
cudaFree(new_data);
cudaFree(data);
cudaFree(param_a);
cudaFree(param_b);
cudaFree(param_c);
cudaFree(param_wrk);
cudaFree(param_bnd);
}