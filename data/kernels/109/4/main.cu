#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cunnx_WindowGate2_updateGradInput_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *gradInput = NULL;
cudaMalloc(&gradInput, XSIZE*YSIZE*sizeof(float));
float *error = NULL;
cudaMalloc(&error, XSIZE*YSIZE*sizeof(float));
float *targetCentroids = NULL;
cudaMalloc(&targetCentroids, XSIZE*YSIZE*sizeof(float));
const float *centroids = NULL;
cudaMalloc(&centroids, XSIZE*YSIZE*sizeof(const float));
const float *input = NULL;
cudaMalloc(&input, XSIZE*YSIZE*sizeof(const float));
const float *inputIndice = NULL;
cudaMalloc(&inputIndice, XSIZE*YSIZE*sizeof(const float));
const float *outputIndice = NULL;
cudaMalloc(&outputIndice, XSIZE*YSIZE*sizeof(const float));
const float *output = NULL;
cudaMalloc(&output, XSIZE*YSIZE*sizeof(const float));
const float *gradOutput = NULL;
cudaMalloc(&gradOutput, XSIZE*YSIZE*sizeof(const float));
int inputSize = XSIZE*YSIZE;
int outputSize = XSIZE*YSIZE;
int inputWindowSize = XSIZE*YSIZE;
int outputWindowSize = XSIZE*YSIZE;
int windowStride = 2;
float c = 2;
float d = 1;
float e = 1;
float lr = 1;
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
cunnx_WindowGate2_updateGradInput_kernel<<<gridBlock,threadBlock>>>(gradInput,error,targetCentroids,centroids,input,inputIndice,outputIndice,output,gradOutput,inputSize,outputSize,inputWindowSize,outputWindowSize,windowStride,c,d,e,lr);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cunnx_WindowGate2_updateGradInput_kernel<<<gridBlock,threadBlock>>>(gradInput,error,targetCentroids,centroids,input,inputIndice,outputIndice,output,gradOutput,inputSize,outputSize,inputWindowSize,outputWindowSize,windowStride,c,d,e,lr);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cunnx_WindowGate2_updateGradInput_kernel<<<gridBlock,threadBlock>>>(gradInput,error,targetCentroids,centroids,input,inputIndice,outputIndice,output,gradOutput,inputSize,outputSize,inputWindowSize,outputWindowSize,windowStride,c,d,e,lr);
cudaDeviceSynchronize();
}
cudaFree(gradInput);
cudaFree(error);
cudaFree(targetCentroids);
cudaFree(centroids);
cudaFree(input);
cudaFree(inputIndice);
cudaFree(outputIndice);
cudaFree(output);
cudaFree(gradOutput);
}