#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "getUnrestricted.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int countx = 1;
int county = 1;
int rows = XSIZE;
int cols = YSIZE;
float *mX = NULL;
cudaMalloc(&mX, XSIZE*YSIZE*sizeof(float));
int mXdim = 1;
float *vY = NULL;
cudaMalloc(&vY, XSIZE*YSIZE*sizeof(float));
int vYdim = 1;
float *mQ = NULL;
cudaMalloc(&mQ, XSIZE*YSIZE*sizeof(float));
int mQdim = 1;
float *mR = NULL;
cudaMalloc(&mR, XSIZE*YSIZE*sizeof(float));
int mRdim = 1;
float *vectB = NULL;
cudaMalloc(&vectB, XSIZE*YSIZE*sizeof(float));
int vectBdim = 1;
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
getUnrestricted<<<gridBlock,threadBlock>>>(countx,county,rows,cols,mX,mXdim,vY,vYdim,mQ,mQdim,mR,mRdim,vectB,vectBdim);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
getUnrestricted<<<gridBlock,threadBlock>>>(countx,county,rows,cols,mX,mXdim,vY,vYdim,mQ,mQdim,mR,mRdim,vectB,vectBdim);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
getUnrestricted<<<gridBlock,threadBlock>>>(countx,county,rows,cols,mX,mXdim,vY,vYdim,mQ,mQdim,mR,mRdim,vectB,vectBdim);
cudaDeviceSynchronize();
}
cudaFree(mX);
cudaFree(vY);
cudaFree(mQ);
cudaFree(mR);
cudaFree(vectB);
}