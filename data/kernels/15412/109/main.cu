#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "stretch_sway_flip_weights_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float *src_weight_gpu = NULL;
cudaMalloc(&src_weight_gpu, XSIZE*YSIZE*sizeof(const float));
float *weight_deform_gpu = NULL;
cudaMalloc(&weight_deform_gpu, XSIZE*YSIZE*sizeof(float));
int nweights = 1;
int n = XSIZE*YSIZE;
int kernel_size = XSIZE*YSIZE;
float angle = 1;
int reverse = 1;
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
stretch_sway_flip_weights_kernel<<<gridBlock,threadBlock>>>(src_weight_gpu,weight_deform_gpu,nweights,n,kernel_size,angle,reverse);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
stretch_sway_flip_weights_kernel<<<gridBlock,threadBlock>>>(src_weight_gpu,weight_deform_gpu,nweights,n,kernel_size,angle,reverse);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
stretch_sway_flip_weights_kernel<<<gridBlock,threadBlock>>>(src_weight_gpu,weight_deform_gpu,nweights,n,kernel_size,angle,reverse);
cudaDeviceSynchronize();
}
cudaFree(src_weight_gpu);
cudaFree(weight_deform_gpu);
}