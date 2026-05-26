#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "bcnn_cuda_im2col_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int n = 1;
const float *data_im = NULL;
cudaMalloc(&data_im, XSIZE*YSIZE*sizeof(const float));
const int height = 1;
const int width = 1;
const int ksize = 1;
const int pad = 1;
const int stride = 1;
const int height_col = 1;
const int width_col = 1;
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
cudaFree(0);
bcnn_cuda_im2col_kernel<<<gridBlock,threadBlock>>>(n,data_im,height,width,ksize,pad,stride,height_col,width_col,data_col);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
bcnn_cuda_im2col_kernel<<<gridBlock,threadBlock>>>(n,data_im,height,width,ksize,pad,stride,height_col,width_col,data_col);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
bcnn_cuda_im2col_kernel<<<gridBlock,threadBlock>>>(n,data_im,height,width,ksize,pad,stride,height_col,width_col,data_col);
cudaDeviceSynchronize();
}
cudaFree(data_im);
cudaFree(data_col);
}