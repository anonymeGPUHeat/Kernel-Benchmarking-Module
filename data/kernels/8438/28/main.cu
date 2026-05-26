#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "mul_sub_grad.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[9][2] = {{1,1024},{4,256},{8,128},{16,64},{32,32},{4,128},{8,64},{1024,1},{512,2}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p; int matrix_start = (argc > 1) ? strtol(argv[1], &p, 10) : 0;
int matrix_end = (argc > 2) ? strtol(argv[2], &p, 10) : 7;
for(int matrix_idx=matrix_start; matrix_idx<matrix_end; matrix_idx++){
for(int block_idx=0; block_idx<9; block_idx++){
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *in1_x = NULL;
cudaMalloc(&in1_x, XSIZE*YSIZE*sizeof(float));
float *in1_d = NULL;
cudaMalloc(&in1_d, XSIZE*YSIZE*sizeof(float));
float *in2_x = NULL;
cudaMalloc(&in2_x, XSIZE*YSIZE*sizeof(float));
float *in2_d = NULL;
cudaMalloc(&in2_d, XSIZE*YSIZE*sizeof(float));
float *out = NULL;
cudaMalloc(&out, XSIZE*YSIZE*sizeof(float));
int in1ScalarCount = 1;
int in2ScalarCount = 1;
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
mul_sub_grad<<<gridBlock,threadBlock>>>(in1_x,in1_d,in2_x,in2_d,out,in1ScalarCount,in2ScalarCount);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
mul_sub_grad<<<gridBlock,threadBlock>>>(in1_x,in1_d,in2_x,in2_d,out,in1ScalarCount,in2ScalarCount);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
mul_sub_grad<<<gridBlock,threadBlock>>>(in1_x,in1_d,in2_x,in2_d,out,in1ScalarCount,in2ScalarCount);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(in1_x);
cudaFree(in1_d);
cudaFree(in2_x);
cudaFree(in2_d);
cudaFree(out);
}
}
}