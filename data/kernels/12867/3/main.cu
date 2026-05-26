#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "pnpoly_cnGPU1.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float *px = NULL;
cudaMalloc(&px, XSIZE*YSIZE*sizeof(const float));
const float *py = NULL;
cudaMalloc(&py, XSIZE*YSIZE*sizeof(const float));
const float *vx = NULL;
cudaMalloc(&vx, XSIZE*YSIZE*sizeof(const float));
const float *vy = NULL;
cudaMalloc(&vy, XSIZE*YSIZE*sizeof(const float));
char *cs = NULL;
cudaMalloc(&cs, XSIZE*YSIZE*sizeof(char));
int npoint = 1;
int nvert = 1;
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
pnpoly_cnGPU1<<<gridBlock,threadBlock>>>(px,py,vx,vy,cs,npoint,nvert);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
pnpoly_cnGPU1<<<gridBlock,threadBlock>>>(px,py,vx,vy,cs,npoint,nvert);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
pnpoly_cnGPU1<<<gridBlock,threadBlock>>>(px,py,vx,vy,cs,npoint,nvert);
cudaDeviceSynchronize();
}
cudaFree(px);
cudaFree(py);
cudaFree(vx);
cudaFree(vy);
cudaFree(cs);
}