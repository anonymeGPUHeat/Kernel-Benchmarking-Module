#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_optflow.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_dx1 = NULL;
cudaMalloc(&d_dx1, XSIZE*YSIZE*sizeof(float));
float *d_dy1 = NULL;
cudaMalloc(&d_dy1, XSIZE*YSIZE*sizeof(float));
float *d_dx2 = NULL;
cudaMalloc(&d_dx2, XSIZE*YSIZE*sizeof(float));
float *d_dy2 = NULL;
cudaMalloc(&d_dy2, XSIZE*YSIZE*sizeof(float));
float *d_dt = NULL;
cudaMalloc(&d_dt, XSIZE*YSIZE*sizeof(float));
float4 *uv = NULL;
cudaMalloc(&uv, XSIZE*YSIZE*sizeof(float4));
float4 *uv1 = NULL;
cudaMalloc(&uv1, XSIZE*YSIZE*sizeof(float4));
int H = YSIZE;
int W = XSIZE;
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
kernel_optflow<<<gridBlock,threadBlock>>>(d_dx1,d_dy1,d_dx2,d_dy2,d_dt,uv,uv1,H,W);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_optflow<<<gridBlock,threadBlock>>>(d_dx1,d_dy1,d_dx2,d_dy2,d_dt,uv,uv1,H,W);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_optflow<<<gridBlock,threadBlock>>>(d_dx1,d_dy1,d_dx2,d_dy2,d_dt,uv,uv1,H,W);
cudaDeviceSynchronize();
}
cudaFree(d_dx1);
cudaFree(d_dy1);
cudaFree(d_dx2);
cudaFree(d_dy2);
cudaFree(d_dt);
cudaFree(uv);
cudaFree(uv1);
}