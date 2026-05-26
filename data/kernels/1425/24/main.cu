#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_getRandomCTD.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *dev_nt = NULL;
cudaMalloc(&dev_nt, XSIZE*YSIZE*sizeof(double));
double *dev_tran = NULL;
cudaMalloc(&dev_tran, XSIZE*YSIZE*sizeof(double));
double *dev_nd = NULL;
cudaMalloc(&dev_nd, XSIZE*YSIZE*sizeof(double));
double *dev_ramD = NULL;
cudaMalloc(&dev_ramD, XSIZE*YSIZE*sizeof(double));
double *dev_nr = NULL;
cudaMalloc(&dev_nr, XSIZE*YSIZE*sizeof(double));
double *dev_ramR = NULL;
cudaMalloc(&dev_ramR, XSIZE*YSIZE*sizeof(double));
unsigned int out = 1;
int rSize = XSIZE*YSIZE;
int tSize = XSIZE*YSIZE;
int dSize = XSIZE*YSIZE;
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
kernel_getRandomCTD<<<gridBlock,threadBlock>>>(dev_nt,dev_tran,dev_nd,dev_ramD,dev_nr,dev_ramR,out,rSize,tSize,dSize);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_getRandomCTD<<<gridBlock,threadBlock>>>(dev_nt,dev_tran,dev_nd,dev_ramD,dev_nr,dev_ramR,out,rSize,tSize,dSize);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_getRandomCTD<<<gridBlock,threadBlock>>>(dev_nt,dev_tran,dev_nd,dev_ramD,dev_nr,dev_ramR,out,rSize,tSize,dSize);
cudaDeviceSynchronize();
}
cudaFree(dev_nt);
cudaFree(dev_tran);
cudaFree(dev_nd);
cudaFree(dev_ramD);
cudaFree(dev_nr);
cudaFree(dev_ramR);
}