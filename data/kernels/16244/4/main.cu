#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "Correlation_forward.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *output = NULL;
cudaMalloc(&output, XSIZE*YSIZE*sizeof(float));
int nOutputChannels = 1;
int outputHeight = YSIZE;
int outputWidth = XSIZE;
float *rInput1 = NULL;
cudaMalloc(&rInput1, XSIZE*YSIZE*sizeof(float));
int nInputChannels = 1;
int inputHeight = YSIZE;
int inputWidth = XSIZE;
float *rInput2 = NULL;
cudaMalloc(&rInput2, XSIZE*YSIZE*sizeof(float));
int pad_size = XSIZE*YSIZE;
int kernel_size = XSIZE*YSIZE;
int max_displacement = 1;
int stride1 = 2;
int stride2 = 2;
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
Correlation_forward<<<gridBlock,threadBlock>>>(output,nOutputChannels,outputHeight,outputWidth,rInput1,nInputChannels,inputHeight,inputWidth,rInput2,pad_size,kernel_size,max_displacement,stride1,stride2);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
Correlation_forward<<<gridBlock,threadBlock>>>(output,nOutputChannels,outputHeight,outputWidth,rInput1,nInputChannels,inputHeight,inputWidth,rInput2,pad_size,kernel_size,max_displacement,stride1,stride2);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
Correlation_forward<<<gridBlock,threadBlock>>>(output,nOutputChannels,outputHeight,outputWidth,rInput1,nInputChannels,inputHeight,inputWidth,rInput2,pad_size,kernel_size,max_displacement,stride1,stride2);
cudaDeviceSynchronize();
}
cudaFree(output);
cudaFree(rInput1);
cudaFree(rInput2);
}