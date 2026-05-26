#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "bp_maxpool.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_preact = NULL;
cudaMalloc(&d_preact, XSIZE*YSIZE*sizeof(float));
float *preact = NULL;
cudaMalloc(&preact, XSIZE*YSIZE*sizeof(float));
float *p_output = NULL;
cudaMalloc(&p_output, XSIZE*YSIZE*sizeof(float));
float *nd_output = NULL;
cudaMalloc(&nd_output, XSIZE*YSIZE*sizeof(float));
const int kernel_size = 1;
const int size = 1;
const int n_size = 1;
const int in_channel = 1;
bool SAME = 1;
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
bp_maxpool<<<gridBlock,threadBlock>>>(d_preact,preact,p_output,nd_output,kernel_size,size,n_size,in_channel,SAME);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
bp_maxpool<<<gridBlock,threadBlock>>>(d_preact,preact,p_output,nd_output,kernel_size,size,n_size,in_channel,SAME);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
bp_maxpool<<<gridBlock,threadBlock>>>(d_preact,preact,p_output,nd_output,kernel_size,size,n_size,in_channel,SAME);
cudaDeviceSynchronize();
}
cudaFree(d_preact);
cudaFree(preact);
cudaFree(p_output);
cudaFree(nd_output);
}