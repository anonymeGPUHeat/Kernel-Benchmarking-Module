#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "trianguler_convolution_gpu_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *dev_I = NULL;
cudaMalloc(&dev_I, XSIZE*YSIZE*sizeof(float));
float *dev_O = NULL;
cudaMalloc(&dev_O, XSIZE*YSIZE*sizeof(float));
float *T0 = NULL;
cudaMalloc(&T0, XSIZE*YSIZE*sizeof(float));
float *T1 = NULL;
cudaMalloc(&T1, XSIZE*YSIZE*sizeof(float));
float *T2 = NULL;
cudaMalloc(&T2, XSIZE*YSIZE*sizeof(float));
int wd = 1;
int ht = 1;
float nrm = 1;
float p = 1;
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
trianguler_convolution_gpu_kernel<<<gridBlock,threadBlock>>>(dev_I,dev_O,T0,T1,T2,wd,ht,nrm,p);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
trianguler_convolution_gpu_kernel<<<gridBlock,threadBlock>>>(dev_I,dev_O,T0,T1,T2,wd,ht,nrm,p);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
trianguler_convolution_gpu_kernel<<<gridBlock,threadBlock>>>(dev_I,dev_O,T0,T1,T2,wd,ht,nrm,p);
cudaDeviceSynchronize();
}
cudaFree(dev_I);
cudaFree(dev_O);
cudaFree(T0);
cudaFree(T1);
cudaFree(T2);
}