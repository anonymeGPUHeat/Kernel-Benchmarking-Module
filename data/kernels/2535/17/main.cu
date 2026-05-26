#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "erodeDepthMapDevice.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_output = NULL;
cudaMalloc(&d_output, XSIZE*YSIZE*sizeof(float));
float *d_input = NULL;
cudaMalloc(&d_input, XSIZE*YSIZE*sizeof(float));
int structureSize = XSIZE*YSIZE;
int width = XSIZE;
int height = YSIZE;
float dThresh = 1;
float fracReq = 1;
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
erodeDepthMapDevice<<<gridBlock,threadBlock>>>(d_output,d_input,structureSize,width,height,dThresh,fracReq);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
erodeDepthMapDevice<<<gridBlock,threadBlock>>>(d_output,d_input,structureSize,width,height,dThresh,fracReq);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
erodeDepthMapDevice<<<gridBlock,threadBlock>>>(d_output,d_input,structureSize,width,height,dThresh,fracReq);
cudaDeviceSynchronize();
}
cudaFree(d_output);
cudaFree(d_input);
}