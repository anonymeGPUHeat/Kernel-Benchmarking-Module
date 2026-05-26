#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "yMaxDeltaIntegralFracKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float *intData = NULL;
cudaMalloc(&intData, XSIZE*YSIZE*sizeof(const float));
const int intDataStrideChannel = 1;
float *tmpArray = NULL;
cudaMalloc(&tmpArray, XSIZE*YSIZE*sizeof(float));
const int batchSize = 1;
const int nInputPlane = 1;
const int nWindows = 1;
const int h = 1;
const int w = 1;
const float *xMin = NULL;
cudaMalloc(&xMin, XSIZE*YSIZE*sizeof(const float));
const float *xMax = NULL;
cudaMalloc(&xMax, XSIZE*YSIZE*sizeof(const float));
const float *yMax = NULL;
cudaMalloc(&yMax, XSIZE*YSIZE*sizeof(const float));
const float *inData = NULL;
cudaMalloc(&inData, XSIZE*YSIZE*sizeof(const float));
const int inDataStrideRow = 1;
const int inDataStrideChannel = 1;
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
yMaxDeltaIntegralFracKernel<<<gridBlock,threadBlock>>>(intData,intDataStrideChannel,tmpArray,batchSize,nInputPlane,nWindows,h,w,xMin,xMax,yMax,inData,inDataStrideRow,inDataStrideChannel);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
yMaxDeltaIntegralFracKernel<<<gridBlock,threadBlock>>>(intData,intDataStrideChannel,tmpArray,batchSize,nInputPlane,nWindows,h,w,xMin,xMax,yMax,inData,inDataStrideRow,inDataStrideChannel);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
yMaxDeltaIntegralFracKernel<<<gridBlock,threadBlock>>>(intData,intDataStrideChannel,tmpArray,batchSize,nInputPlane,nWindows,h,w,xMin,xMax,yMax,inData,inDataStrideRow,inDataStrideChannel);
cudaDeviceSynchronize();
}
cudaFree(intData);
cudaFree(tmpArray);
cudaFree(xMin);
cudaFree(xMax);
cudaFree(yMax);
cudaFree(inData);
}