#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "THCudaTensor_kernel_indexSelect.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *tensor = NULL;
cudaMalloc(&tensor, XSIZE*YSIZE*sizeof(float));
float *src = NULL;
cudaMalloc(&src, XSIZE*YSIZE*sizeof(float));
long *src_stride = NULL;
cudaMalloc(&src_stride, XSIZE*YSIZE*sizeof(long));
float *index = NULL;
cudaMalloc(&index, XSIZE*YSIZE*sizeof(float));
long src_nDim = 1;
int dim = 2;
long idx_size = XSIZE*YSIZE;
long tensor_size = XSIZE*YSIZE;
long size_dim = XSIZE*YSIZE;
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
THCudaTensor_kernel_indexSelect<<<gridBlock,threadBlock>>>(tensor,src,src_stride,index,src_nDim,dim,idx_size,tensor_size,size_dim);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
THCudaTensor_kernel_indexSelect<<<gridBlock,threadBlock>>>(tensor,src,src_stride,index,src_nDim,dim,idx_size,tensor_size,size_dim);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
THCudaTensor_kernel_indexSelect<<<gridBlock,threadBlock>>>(tensor,src,src_stride,index,src_nDim,dim,idx_size,tensor_size,size_dim);
cudaDeviceSynchronize();
}
cudaFree(tensor);
cudaFree(src);
cudaFree(src_stride);
cudaFree(index);
}