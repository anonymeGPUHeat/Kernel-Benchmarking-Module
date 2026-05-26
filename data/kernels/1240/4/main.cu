#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "correctBounds.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *d_ub = NULL;
cudaMalloc(&d_ub, XSIZE*YSIZE*sizeof(double));
double *d_lb = NULL;
cudaMalloc(&d_lb, XSIZE*YSIZE*sizeof(double));
int nRxns = 1;
double *d_prevPoint = NULL;
cudaMalloc(&d_prevPoint, XSIZE*YSIZE*sizeof(double));
double alpha = 2;
double beta = 2;
double *d_centerPoint = NULL;
cudaMalloc(&d_centerPoint, XSIZE*YSIZE*sizeof(double));
double *points = NULL;
cudaMalloc(&points, XSIZE*YSIZE*sizeof(double));
int pointsPerFile = 1;
int pointCount = 1;
int index = 1;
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
correctBounds<<<gridBlock,threadBlock>>>(d_ub,d_lb,nRxns,d_prevPoint,alpha,beta,d_centerPoint,points,pointsPerFile,pointCount,index);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
correctBounds<<<gridBlock,threadBlock>>>(d_ub,d_lb,nRxns,d_prevPoint,alpha,beta,d_centerPoint,points,pointsPerFile,pointCount,index);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
correctBounds<<<gridBlock,threadBlock>>>(d_ub,d_lb,nRxns,d_prevPoint,alpha,beta,d_centerPoint,points,pointsPerFile,pointCount,index);
cudaDeviceSynchronize();
}
cudaFree(d_ub);
cudaFree(d_lb);
cudaFree(d_prevPoint);
cudaFree(d_centerPoint);
cudaFree(points);
}