#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "bcnn_grad_scales_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *x_norm = NULL;
cudaMalloc(&x_norm, XSIZE*YSIZE*sizeof(float));
float *delta = NULL;
cudaMalloc(&delta, XSIZE*YSIZE*sizeof(float));
int batch = 2;
int n = XSIZE*YSIZE;
int size = XSIZE*YSIZE;
float *scale_updates = NULL;
cudaMalloc(&scale_updates, XSIZE*YSIZE*sizeof(float));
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
bcnn_grad_scales_kernel<<<gridBlock,threadBlock>>>(x_norm,delta,batch,n,size,scale_updates);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
bcnn_grad_scales_kernel<<<gridBlock,threadBlock>>>(x_norm,delta,batch,n,size,scale_updates);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
bcnn_grad_scales_kernel<<<gridBlock,threadBlock>>>(x_norm,delta,batch,n,size,scale_updates);
cudaDeviceSynchronize();
}
cudaFree(x_norm);
cudaFree(delta);
cudaFree(scale_updates);
}