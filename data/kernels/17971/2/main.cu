#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "tissueGPU4Kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *d_tisspoints = NULL;
cudaMalloc(&d_tisspoints, XSIZE*YSIZE*sizeof(int));
float *d_dtt000 = NULL;
cudaMalloc(&d_dtt000, XSIZE*YSIZE*sizeof(float));
float *d_qtp000 = NULL;
cudaMalloc(&d_qtp000, XSIZE*YSIZE*sizeof(float));
float *d_xt = NULL;
cudaMalloc(&d_xt, XSIZE*YSIZE*sizeof(float));
float *d_rt = NULL;
cudaMalloc(&d_rt, XSIZE*YSIZE*sizeof(float));
int nnt = 1;
int step = 1;
float diff = 1;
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
tissueGPU4Kernel<<<gridBlock,threadBlock>>>(d_tisspoints,d_dtt000,d_qtp000,d_xt,d_rt,nnt,step,diff);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
tissueGPU4Kernel<<<gridBlock,threadBlock>>>(d_tisspoints,d_dtt000,d_qtp000,d_xt,d_rt,nnt,step,diff);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
tissueGPU4Kernel<<<gridBlock,threadBlock>>>(d_tisspoints,d_dtt000,d_qtp000,d_xt,d_rt,nnt,step,diff);
cudaDeviceSynchronize();
}
cudaFree(d_tisspoints);
cudaFree(d_dtt000);
cudaFree(d_qtp000);
cudaFree(d_xt);
cudaFree(d_rt);
}