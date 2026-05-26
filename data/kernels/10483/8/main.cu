#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "pathAdjacencyKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int noTransitions = 1;
int noSegments = 1;
float *XY1 = NULL;
cudaMalloc(&XY1, XSIZE*YSIZE*sizeof(float));
float *XY2 = NULL;
cudaMalloc(&XY2, XSIZE*YSIZE*sizeof(float));
float *X4_X3 = NULL;
cudaMalloc(&X4_X3, XSIZE*YSIZE*sizeof(float));
float *Y4_Y3 = NULL;
cudaMalloc(&Y4_Y3, XSIZE*YSIZE*sizeof(float));
float *X2_X1 = NULL;
cudaMalloc(&X2_X1, XSIZE*YSIZE*sizeof(float));
float *Y2_Y1 = NULL;
cudaMalloc(&Y2_Y1, XSIZE*YSIZE*sizeof(float));
int *adjacency = NULL;
cudaMalloc(&adjacency, XSIZE*YSIZE*sizeof(int));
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
pathAdjacencyKernel<<<gridBlock,threadBlock>>>(noTransitions,noSegments,XY1,XY2,X4_X3,Y4_Y3,X2_X1,Y2_Y1,adjacency);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
pathAdjacencyKernel<<<gridBlock,threadBlock>>>(noTransitions,noSegments,XY1,XY2,X4_X3,Y4_Y3,X2_X1,Y2_Y1,adjacency);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
pathAdjacencyKernel<<<gridBlock,threadBlock>>>(noTransitions,noSegments,XY1,XY2,X4_X3,Y4_Y3,X2_X1,Y2_Y1,adjacency);
cudaDeviceSynchronize();
}
cudaFree(XY1);
cudaFree(XY2);
cudaFree(X4_X3);
cudaFree(Y4_Y3);
cudaFree(X2_X1);
cudaFree(Y2_Y1);
cudaFree(adjacency);
}