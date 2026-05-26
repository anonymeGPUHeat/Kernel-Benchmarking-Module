#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cuda_conv2D_updateDeltas.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *delta = NULL;
cudaMalloc(&delta, XSIZE*YSIZE*sizeof(double));
double *biasDelta = NULL;
cudaMalloc(&biasDelta, XSIZE*YSIZE*sizeof(double));
const double *upStreamActivation = NULL;
cudaMalloc(&upStreamActivation, XSIZE*YSIZE*sizeof(const double));
const double *err = NULL;
cudaMalloc(&err, XSIZE*YSIZE*sizeof(const double));
double momentum = 1;
size_t kernelCount = 1;
size_t kernelRows = 1;
size_t kernelCols = 1;
size_t outputRows = 1;
size_t outputCols = 1;
size_t inputChannels = 1;
size_t inputRows = 1;
size_t inputCols = 1;
size_t padding = 1;
size_t stride = 2;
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
cuda_conv2D_updateDeltas<<<gridBlock,threadBlock>>>(delta,biasDelta,upStreamActivation,err,momentum,kernelCount,kernelRows,kernelCols,outputRows,outputCols,inputChannels,inputRows,inputCols,padding,stride);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cuda_conv2D_updateDeltas<<<gridBlock,threadBlock>>>(delta,biasDelta,upStreamActivation,err,momentum,kernelCount,kernelRows,kernelCols,outputRows,outputCols,inputChannels,inputRows,inputCols,padding,stride);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cuda_conv2D_updateDeltas<<<gridBlock,threadBlock>>>(delta,biasDelta,upStreamActivation,err,momentum,kernelCount,kernelRows,kernelCols,outputRows,outputCols,inputChannels,inputRows,inputCols,padding,stride);
cudaDeviceSynchronize();
}
cudaFree(delta);
cudaFree(biasDelta);
cudaFree(upStreamActivation);
cudaFree(err);
}