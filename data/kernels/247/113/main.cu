#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "hessianKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_output = NULL;
cudaMalloc(&d_output, XSIZE*YSIZE*sizeof(float));
const float *d_gxx = NULL;
cudaMalloc(&d_gxx, XSIZE*YSIZE*sizeof(const float));
const float *d_gxy = NULL;
cudaMalloc(&d_gxy, XSIZE*YSIZE*sizeof(const float));
const float *d_gxz = NULL;
cudaMalloc(&d_gxz, XSIZE*YSIZE*sizeof(const float));
const float *d_gyy = NULL;
cudaMalloc(&d_gyy, XSIZE*YSIZE*sizeof(const float));
const float *d_gyz = NULL;
cudaMalloc(&d_gyz, XSIZE*YSIZE*sizeof(const float));
const float *d_gzz = NULL;
cudaMalloc(&d_gzz, XSIZE*YSIZE*sizeof(const float));
float sigma = 1;
int imageW = 1;
int imageH = 1;
int imageD = 1;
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
hessianKernel<<<gridBlock,threadBlock>>>(d_output,d_gxx,d_gxy,d_gxz,d_gyy,d_gyz,d_gzz,sigma,imageW,imageH,imageD);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
hessianKernel<<<gridBlock,threadBlock>>>(d_output,d_gxx,d_gxy,d_gxz,d_gyy,d_gyz,d_gzz,sigma,imageW,imageH,imageD);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
hessianKernel<<<gridBlock,threadBlock>>>(d_output,d_gxx,d_gxy,d_gxz,d_gyy,d_gyz,d_gzz,sigma,imageW,imageH,imageD);
cudaDeviceSynchronize();
}
cudaFree(d_output);
cudaFree(d_gxx);
cudaFree(d_gxy);
cudaFree(d_gxz);
cudaFree(d_gyy);
cudaFree(d_gyz);
cudaFree(d_gzz);
}