#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "calcDenseBackwardGPU.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *dz_in = NULL;
cudaMalloc(&dz_in, XSIZE*YSIZE*sizeof(float));
float *dz = NULL;
cudaMalloc(&dz, XSIZE*YSIZE*sizeof(float));
float *in = NULL;
cudaMalloc(&in, XSIZE*YSIZE*sizeof(float));
float *weights = NULL;
cudaMalloc(&weights, XSIZE*YSIZE*sizeof(float));
float *biases = NULL;
cudaMalloc(&biases, XSIZE*YSIZE*sizeof(float));
float *gradients = NULL;
cudaMalloc(&gradients, XSIZE*YSIZE*sizeof(float));
float *dW = NULL;
cudaMalloc(&dW, XSIZE*YSIZE*sizeof(float));
float *dB = NULL;
cudaMalloc(&dB, XSIZE*YSIZE*sizeof(float));
int batch_size = XSIZE*YSIZE;
int in_size_x = XSIZE*YSIZE;
int in_size_y = XSIZE*YSIZE;
int in_size_z = XSIZE*YSIZE;
int out_size_x = XSIZE*YSIZE;
int out_size_y = XSIZE*YSIZE;
int out_size_z = XSIZE*YSIZE;
float momentum = 1;
float decay = 1;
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
calcDenseBackwardGPU<<<gridBlock,threadBlock>>>(dz_in,dz,in,weights,biases,gradients,dW,dB,batch_size,in_size_x,in_size_y,in_size_z,out_size_x,out_size_y,out_size_z,momentum,decay);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
calcDenseBackwardGPU<<<gridBlock,threadBlock>>>(dz_in,dz,in,weights,biases,gradients,dW,dB,batch_size,in_size_x,in_size_y,in_size_z,out_size_x,out_size_y,out_size_z,momentum,decay);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
calcDenseBackwardGPU<<<gridBlock,threadBlock>>>(dz_in,dz,in,weights,biases,gradients,dW,dB,batch_size,in_size_x,in_size_y,in_size_z,out_size_x,out_size_y,out_size_z,momentum,decay);
cudaDeviceSynchronize();
}
cudaFree(dz_in);
cudaFree(dz);
cudaFree(in);
cudaFree(weights);
cudaFree(biases);
cudaFree(gradients);
cudaFree(dW);
cudaFree(dB);
}