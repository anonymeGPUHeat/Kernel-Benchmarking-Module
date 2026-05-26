#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "scatterKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const unsigned int *d_In = NULL;
cudaMalloc(&d_In, XSIZE*YSIZE*sizeof(const unsigned int));
const unsigned int *d_InPos = NULL;
cudaMalloc(&d_InPos, XSIZE*YSIZE*sizeof(const unsigned int));
const unsigned int *d_FalseKeyAddresses = NULL;
cudaMalloc(&d_FalseKeyAddresses, XSIZE*YSIZE*sizeof(const unsigned int));
unsigned int *d_Out = NULL;
cudaMalloc(&d_Out, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_OutPos = NULL;
cudaMalloc(&d_OutPos, XSIZE*YSIZE*sizeof(unsigned int));
const unsigned int totalFalses = 1;
size_t size = XSIZE*YSIZE;
unsigned int bitPos = 1;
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
scatterKernel<<<gridBlock,threadBlock>>>(d_In,d_InPos,d_FalseKeyAddresses,d_Out,d_OutPos,totalFalses,size,bitPos);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
scatterKernel<<<gridBlock,threadBlock>>>(d_In,d_InPos,d_FalseKeyAddresses,d_Out,d_OutPos,totalFalses,size,bitPos);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
scatterKernel<<<gridBlock,threadBlock>>>(d_In,d_InPos,d_FalseKeyAddresses,d_Out,d_OutPos,totalFalses,size,bitPos);
cudaDeviceSynchronize();
}
cudaFree(d_In);
cudaFree(d_InPos);
cudaFree(d_FalseKeyAddresses);
cudaFree(d_Out);
cudaFree(d_OutPos);
}