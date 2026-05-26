#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cunnx_BlockSparse_accGradParameters_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *gradWeight = NULL;
cudaMalloc(&gradWeight, XSIZE*YSIZE*sizeof(float));
float *gradBias = NULL;
cudaMalloc(&gradBias, XSIZE*YSIZE*sizeof(float));
float *gradOutput = NULL;
cudaMalloc(&gradOutput, XSIZE*YSIZE*sizeof(float));
float *input = NULL;
cudaMalloc(&input, XSIZE*YSIZE*sizeof(float));
float *inputIndice = NULL;
cudaMalloc(&inputIndice, XSIZE*YSIZE*sizeof(float));
float *outputIndice = NULL;
cudaMalloc(&outputIndice, XSIZE*YSIZE*sizeof(float));
int inputSize = XSIZE*YSIZE;
int outputSize = XSIZE*YSIZE;
int nInputBlock = 1;
int nOutputBlock = 1;
int inputWindowSize = XSIZE*YSIZE;
int outputWindowSize = XSIZE*YSIZE;
float scale = 2;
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
cunnx_BlockSparse_accGradParameters_kernel<<<gridBlock,threadBlock>>>(gradWeight,gradBias,gradOutput,input,inputIndice,outputIndice,inputSize,outputSize,nInputBlock,nOutputBlock,inputWindowSize,outputWindowSize,scale);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cunnx_BlockSparse_accGradParameters_kernel<<<gridBlock,threadBlock>>>(gradWeight,gradBias,gradOutput,input,inputIndice,outputIndice,inputSize,outputSize,nInputBlock,nOutputBlock,inputWindowSize,outputWindowSize,scale);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cunnx_BlockSparse_accGradParameters_kernel<<<gridBlock,threadBlock>>>(gradWeight,gradBias,gradOutput,input,inputIndice,outputIndice,inputSize,outputSize,nInputBlock,nOutputBlock,inputWindowSize,outputWindowSize,scale);
cudaDeviceSynchronize();
}
cudaFree(gradWeight);
cudaFree(gradBias);
cudaFree(gradOutput);
cudaFree(input);
cudaFree(inputIndice);
cudaFree(outputIndice);
}