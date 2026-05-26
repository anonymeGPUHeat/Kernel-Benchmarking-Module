#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "tissueGPU3Kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_tissxyz = NULL;
cudaMalloc(&d_tissxyz, XSIZE*YSIZE*sizeof(float));
float *d_vessxyz = NULL;
cudaMalloc(&d_vessxyz, XSIZE*YSIZE*sizeof(float));
float *d_pt000 = NULL;
cudaMalloc(&d_pt000, XSIZE*YSIZE*sizeof(float));
float *d_qv000 = NULL;
cudaMalloc(&d_qv000, XSIZE*YSIZE*sizeof(float));
int nnt = 1;
int nnv = 1;
int is2d = 1;
float req = 1;
float r2d = 1;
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
tissueGPU3Kernel<<<gridBlock,threadBlock>>>(d_tissxyz,d_vessxyz,d_pt000,d_qv000,nnt,nnv,is2d,req,r2d);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
tissueGPU3Kernel<<<gridBlock,threadBlock>>>(d_tissxyz,d_vessxyz,d_pt000,d_qv000,nnt,nnv,is2d,req,r2d);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
tissueGPU3Kernel<<<gridBlock,threadBlock>>>(d_tissxyz,d_vessxyz,d_pt000,d_qv000,nnt,nnv,is2d,req,r2d);
cudaDeviceSynchronize();
}
cudaFree(d_tissxyz);
cudaFree(d_vessxyz);
cudaFree(d_pt000);
cudaFree(d_qv000);
}