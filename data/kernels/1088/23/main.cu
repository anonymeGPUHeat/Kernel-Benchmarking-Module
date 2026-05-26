#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel2DXYp.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *dataOutput = NULL;
cudaMalloc(&dataOutput, XSIZE*YSIZE*sizeof(double));
double *dataInput = NULL;
cudaMalloc(&dataInput, XSIZE*YSIZE*sizeof(double));
double *boundaryTop = NULL;
cudaMalloc(&boundaryTop, XSIZE*YSIZE*sizeof(double));
double *boundaryBottom = NULL;
cudaMalloc(&boundaryBottom, XSIZE*YSIZE*sizeof(double));
const double *weights = NULL;
cudaMalloc(&weights, XSIZE*YSIZE*sizeof(const double));
const int numSten = 1;
const int numStenHoriz = 1;
const int numStenLeft = 1;
const int numStenRight = 1;
const int numStenVert = 1;
const int numStenTop = 1;
const int numStenBottom = 1;
const int nxLocal = 1;
const int nyLocal = 1;
const int BLOCK_X = 1;
const int BLOCK_Y = 1;
const int nx = 1;
const int nyTile = 1;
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
kernel2DXYp<<<gridBlock,threadBlock>>>(dataOutput,dataInput,boundaryTop,boundaryBottom,weights,numSten,numStenHoriz,numStenLeft,numStenRight,numStenVert,numStenTop,numStenBottom,nxLocal,nyLocal,BLOCK_X,BLOCK_Y,nx,nyTile);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel2DXYp<<<gridBlock,threadBlock>>>(dataOutput,dataInput,boundaryTop,boundaryBottom,weights,numSten,numStenHoriz,numStenLeft,numStenRight,numStenVert,numStenTop,numStenBottom,nxLocal,nyLocal,BLOCK_X,BLOCK_Y,nx,nyTile);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel2DXYp<<<gridBlock,threadBlock>>>(dataOutput,dataInput,boundaryTop,boundaryBottom,weights,numSten,numStenHoriz,numStenLeft,numStenRight,numStenVert,numStenTop,numStenBottom,nxLocal,nyLocal,BLOCK_X,BLOCK_Y,nx,nyTile);
cudaDeviceSynchronize();
}
cudaFree(dataOutput);
cudaFree(dataInput);
cudaFree(boundaryTop);
cudaFree(boundaryBottom);
cudaFree(weights);
}