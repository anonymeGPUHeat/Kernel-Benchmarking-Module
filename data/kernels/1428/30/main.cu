#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "pointwise_add.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_res = NULL;
cudaMalloc(&d_res, XSIZE*YSIZE*sizeof(float));
const float *d_op1 = NULL;
cudaMalloc(&d_op1, XSIZE*YSIZE*sizeof(const float));
const float *d_op2 = NULL;
cudaMalloc(&d_op2, XSIZE*YSIZE*sizeof(const float));
const int len = 1;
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
pointwise_add<<<gridBlock,threadBlock>>>(d_res,d_op1,d_op2,len);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
pointwise_add<<<gridBlock,threadBlock>>>(d_res,d_op1,d_op2,len);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
pointwise_add<<<gridBlock,threadBlock>>>(d_res,d_op1,d_op2,len);
cudaDeviceSynchronize();
}
cudaFree(d_res);
cudaFree(d_op1);
cudaFree(d_op2);
}