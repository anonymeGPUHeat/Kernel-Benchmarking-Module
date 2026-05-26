#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cuSincInterpolation_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int nImages = 1;
const float *imagesIn = NULL;
cudaMalloc(&imagesIn, XSIZE*YSIZE*sizeof(const float));
const int inNX = 1;
const int inNY = 1;
float *imagesOut = NULL;
cudaMalloc(&imagesOut, XSIZE*YSIZE*sizeof(float));
const int outNX = 1;
const int outNY = 1;
const float *r_filter_ = NULL;
cudaMalloc(&r_filter_, XSIZE*YSIZE*sizeof(const float));
const int i_covs_ = 1;
const int i_decfactor_ = 1;
const int i_intplength_ = 1;
const int i_startX = 1;
const int i_startY = 1;
const int i_int_size = 1;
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
cuSincInterpolation_kernel<<<gridBlock,threadBlock>>>(nImages,imagesIn,inNX,inNY,imagesOut,outNX,outNY,r_filter_,i_covs_,i_decfactor_,i_intplength_,i_startX,i_startY,i_int_size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cuSincInterpolation_kernel<<<gridBlock,threadBlock>>>(nImages,imagesIn,inNX,inNY,imagesOut,outNX,outNY,r_filter_,i_covs_,i_decfactor_,i_intplength_,i_startX,i_startY,i_int_size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cuSincInterpolation_kernel<<<gridBlock,threadBlock>>>(nImages,imagesIn,inNX,inNY,imagesOut,outNX,outNY,r_filter_,i_covs_,i_decfactor_,i_intplength_,i_startX,i_startY,i_int_size);
cudaDeviceSynchronize();
}
cudaFree(imagesIn);
cudaFree(imagesOut);
cudaFree(r_filter_);
}