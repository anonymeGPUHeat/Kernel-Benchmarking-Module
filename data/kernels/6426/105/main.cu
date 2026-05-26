#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "onBothBufferOperatorKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int warpWidth = 1;
const int input0OffsetX = 1;
const int input0OffsetY = 1;
const int input0Width = 1;
const int input0Height = 1;
const uint32_t *input0Buffer = NULL;
cudaMalloc(&input0Buffer, XSIZE*YSIZE*sizeof(const uint32_t));
const int input1OffsetX = 1;
const int input1OffsetY = 1;
const int input1Width = 1;
const int input1Height = 1;
const uint32_t *input1Buffer = NULL;
cudaMalloc(&input1Buffer, XSIZE*YSIZE*sizeof(const uint32_t));
const int outputOffsetX = 1;
const int outputOffsetY = 1;
const int outputWidth = 1;
const int outputHeight = 1;
uint32_t *outputMask = NULL;
cudaMalloc(&outputMask, XSIZE*YSIZE*sizeof(uint32_t));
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
onBothBufferOperatorKernel<<<gridBlock,threadBlock>>>(warpWidth,input0OffsetX,input0OffsetY,input0Width,input0Height,input0Buffer,input1OffsetX,input1OffsetY,input1Width,input1Height,input1Buffer,outputOffsetX,outputOffsetY,outputWidth,outputHeight,outputMask);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
onBothBufferOperatorKernel<<<gridBlock,threadBlock>>>(warpWidth,input0OffsetX,input0OffsetY,input0Width,input0Height,input0Buffer,input1OffsetX,input1OffsetY,input1Width,input1Height,input1Buffer,outputOffsetX,outputOffsetY,outputWidth,outputHeight,outputMask);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
onBothBufferOperatorKernel<<<gridBlock,threadBlock>>>(warpWidth,input0OffsetX,input0OffsetY,input0Width,input0Height,input0Buffer,input1OffsetX,input1OffsetY,input1Width,input1Height,input1Buffer,outputOffsetX,outputOffsetY,outputWidth,outputHeight,outputMask);
cudaDeviceSynchronize();
}
cudaFree(input0Buffer);
cudaFree(input1Buffer);
cudaFree(outputMask);
}