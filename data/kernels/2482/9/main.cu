#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "back_prop_kernel_batch.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *device_output = NULL;
cudaMalloc(&device_output, XSIZE*YSIZE*sizeof(float));
float *inP = NULL;
cudaMalloc(&inP, XSIZE*YSIZE*sizeof(float));
float *m_hidden = NULL;
cudaMalloc(&m_hidden, XSIZE*YSIZE*sizeof(float));
float *weights_2 = NULL;
cudaMalloc(&weights_2, XSIZE*YSIZE*sizeof(float));
float *o_errG = NULL;
cudaMalloc(&o_errG, XSIZE*YSIZE*sizeof(float));
int nInput = 1;
int nHidden = 1;
int nOutput = 1;
float l_R = 1;
int batchSize = XSIZE*YSIZE;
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
back_prop_kernel_batch<<<gridBlock,threadBlock>>>(device_output,inP,m_hidden,weights_2,o_errG,nInput,nHidden,nOutput,l_R,batchSize);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
back_prop_kernel_batch<<<gridBlock,threadBlock>>>(device_output,inP,m_hidden,weights_2,o_errG,nInput,nHidden,nOutput,l_R,batchSize);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
back_prop_kernel_batch<<<gridBlock,threadBlock>>>(device_output,inP,m_hidden,weights_2,o_errG,nInput,nHidden,nOutput,l_R,batchSize);
cudaDeviceSynchronize();
}
cudaFree(device_output);
cudaFree(inP);
cudaFree(m_hidden);
cudaFree(weights_2);
cudaFree(o_errG);
}