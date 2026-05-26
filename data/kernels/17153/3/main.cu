#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "operator_mean_h.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float *input1 = NULL;
cudaMalloc(&input1, XSIZE*YSIZE*sizeof(const float));
float *output = NULL;
cudaMalloc(&output, XSIZE*YSIZE*sizeof(float));
const int *input1_shape = NULL;
cudaMalloc(&input1_shape, XSIZE*YSIZE*sizeof(const int));
int input1_dims = 1;
const int *temp_shape = NULL;
cudaMalloc(&temp_shape, XSIZE*YSIZE*sizeof(const int));
int dim = 2;
int dim_stride = 2;
int size = XSIZE*YSIZE;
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
operator_mean_h<<<gridBlock,threadBlock>>>(input1,output,input1_shape,input1_dims,temp_shape,dim,dim_stride,size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
operator_mean_h<<<gridBlock,threadBlock>>>(input1,output,input1_shape,input1_dims,temp_shape,dim,dim_stride,size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
operator_mean_h<<<gridBlock,threadBlock>>>(input1,output,input1_shape,input1_dims,temp_shape,dim,dim_stride,size);
cudaDeviceSynchronize();
}
cudaFree(input1);
cudaFree(output);
cudaFree(input1_shape);
cudaFree(temp_shape);
}