#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "im2col_kernel.cu"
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
int n = XSIZE*YSIZE;
float *data_im = NULL;
cudaMalloc(&data_im, XSIZE*YSIZE*sizeof(float));
int height = YSIZE;
int width = XSIZE;
int ksize_h = XSIZE*YSIZE;
int ksize_w = XSIZE*YSIZE;
int pad_h = 1;
int pad_w = 1;
int stride_h = 2;
int stride_w = 2;
int dilation_h = 1;
int dilation_w = 1;
int height_col = YSIZE;
int width_col = XSIZE;
float *data_col = NULL;
cudaMalloc(&data_col, XSIZE*YSIZE*sizeof(float));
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
im2col_kernel<<<gridBlock,threadBlock>>>(n,data_im,height,width,ksize_h,ksize_w,pad_h,pad_w,stride_h,stride_w,dilation_h,dilation_w,height_col,width_col,data_col);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
im2col_kernel<<<gridBlock,threadBlock>>>(n,data_im,height,width,ksize_h,ksize_w,pad_h,pad_w,stride_h,stride_w,dilation_h,dilation_w,height_col,width_col,data_col);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
im2col_kernel<<<gridBlock,threadBlock>>>(n,data_im,height,width,ksize_h,ksize_w,pad_h,pad_w,stride_h,stride_w,dilation_h,dilation_w,height_col,width_col,data_col);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(data_im);
cudaFree(data_col);
}
}
}