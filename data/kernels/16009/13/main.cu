#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "ComputeRobustnessMask.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float3 __restrict__ *rawImgRef = NULL;
cudaMalloc(&rawImgRef, XSIZE*YSIZE*sizeof(const float3 __restrict__));
const float3 __restrict__ *rawImgMoved = NULL;
cudaMalloc(&rawImgMoved, XSIZE*YSIZE*sizeof(const float3 __restrict__));
float4 __restrict__ *robustnessMask = NULL;
cudaMalloc(&robustnessMask, XSIZE*YSIZE*sizeof(float4 __restrict__));
cudaTextureObject_t texUV = 1;
int imgWidth = XSIZE;
int imgHeight = YSIZE;
int imgPitch = 2;
int maskPitch = 2;
float alpha = 2;
float beta = 2;
float thresholdM = 1;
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
ComputeRobustnessMask<<<gridBlock,threadBlock>>>(rawImgRef,rawImgMoved,robustnessMask,texUV,imgWidth,imgHeight,imgPitch,maskPitch,alpha,beta,thresholdM);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
ComputeRobustnessMask<<<gridBlock,threadBlock>>>(rawImgRef,rawImgMoved,robustnessMask,texUV,imgWidth,imgHeight,imgPitch,maskPitch,alpha,beta,thresholdM);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
ComputeRobustnessMask<<<gridBlock,threadBlock>>>(rawImgRef,rawImgMoved,robustnessMask,texUV,imgWidth,imgHeight,imgPitch,maskPitch,alpha,beta,thresholdM);
cudaDeviceSynchronize();
}
cudaFree(rawImgRef);
cudaFree(rawImgMoved);
cudaFree(robustnessMask);
}