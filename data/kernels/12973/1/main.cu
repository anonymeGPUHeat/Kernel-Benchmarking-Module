#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "elementMulMatrixKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *dev_w = NULL;
cudaMalloc(&dev_w, XSIZE*YSIZE*sizeof(double));
const double *dev_U = NULL;
cudaMalloc(&dev_U, XSIZE*YSIZE*sizeof(const double));
const double *dev_V = NULL;
cudaMalloc(&dev_V, XSIZE*YSIZE*sizeof(const double));
unsigned int index_row_i = 1;
unsigned int index_column_j = 1;
unsigned int dim1_U = 1;
unsigned int dim1_V = 1;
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
elementMulMatrixKernel<<<gridBlock,threadBlock>>>(dev_w,dev_U,dev_V,index_row_i,index_column_j,dim1_U,dim1_V);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
elementMulMatrixKernel<<<gridBlock,threadBlock>>>(dev_w,dev_U,dev_V,index_row_i,index_column_j,dim1_U,dim1_V);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
elementMulMatrixKernel<<<gridBlock,threadBlock>>>(dev_w,dev_U,dev_V,index_row_i,index_column_j,dim1_U,dim1_V);
cudaDeviceSynchronize();
}
cudaFree(dev_w);
cudaFree(dev_U);
cudaFree(dev_V);
}