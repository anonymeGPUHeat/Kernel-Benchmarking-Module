#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "jacobiCsr.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *x = NULL;
cudaMalloc(&x, XSIZE*YSIZE*sizeof(float));
const float *diagonal_values = NULL;
cudaMalloc(&diagonal_values, XSIZE*YSIZE*sizeof(const float));
const float *values = NULL;
cudaMalloc(&values, XSIZE*YSIZE*sizeof(const float));
const int *rowPtr = NULL;
cudaMalloc(&rowPtr, XSIZE*YSIZE*sizeof(const int));
const int *colIdx = NULL;
cudaMalloc(&colIdx, XSIZE*YSIZE*sizeof(const int));
const float *y = NULL;
cudaMalloc(&y, XSIZE*YSIZE*sizeof(const float));
const int size = 1;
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
jacobiCsr<<<gridBlock,threadBlock>>>(x,diagonal_values,values,rowPtr,colIdx,y,size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
jacobiCsr<<<gridBlock,threadBlock>>>(x,diagonal_values,values,rowPtr,colIdx,y,size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
jacobiCsr<<<gridBlock,threadBlock>>>(x,diagonal_values,values,rowPtr,colIdx,y,size);
cudaDeviceSynchronize();
}
cudaFree(x);
cudaFree(diagonal_values);
cudaFree(values);
cudaFree(rowPtr);
cudaFree(colIdx);
cudaFree(y);
}