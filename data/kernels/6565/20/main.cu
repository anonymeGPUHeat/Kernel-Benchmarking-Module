#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "calcConvolutionForwardGPU.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *out = NULL;
cudaMalloc(&out, XSIZE*YSIZE*sizeof(float));
float *padded_in = NULL;
cudaMalloc(&padded_in, XSIZE*YSIZE*sizeof(float));
float *filters = NULL;
cudaMalloc(&filters, XSIZE*YSIZE*sizeof(float));
int padded_in_size_x = XSIZE*YSIZE;
int padded_in_size_y = XSIZE*YSIZE;
int padded_in_size_z = XSIZE*YSIZE;
int batch_size = XSIZE*YSIZE;
int out_size_x = XSIZE*YSIZE;
int out_size_y = XSIZE*YSIZE;
int out_size_z = XSIZE*YSIZE;
int kernel_size = XSIZE*YSIZE;
int stride = 2;
int filter_size = XSIZE*YSIZE;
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
calcConvolutionForwardGPU<<<gridBlock,threadBlock>>>(out,padded_in,filters,padded_in_size_x,padded_in_size_y,padded_in_size_z,batch_size,out_size_x,out_size_y,out_size_z,kernel_size,stride,filter_size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
calcConvolutionForwardGPU<<<gridBlock,threadBlock>>>(out,padded_in,filters,padded_in_size_x,padded_in_size_y,padded_in_size_z,batch_size,out_size_x,out_size_y,out_size_z,kernel_size,stride,filter_size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
calcConvolutionForwardGPU<<<gridBlock,threadBlock>>>(out,padded_in,filters,padded_in_size_x,padded_in_size_y,padded_in_size_z,batch_size,out_size_x,out_size_y,out_size_z,kernel_size,stride,filter_size);
cudaDeviceSynchronize();
}
cudaFree(out);
cudaFree(padded_in);
cudaFree(filters);
}