#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "CombineScreen.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_postEdge1 = NULL;
cudaMalloc(&d_postEdge1, XSIZE*YSIZE*sizeof(float));
float *d_postEdge2 = NULL;
cudaMalloc(&d_postEdge2, XSIZE*YSIZE*sizeof(float));
float *d_postGradient1 = NULL;
cudaMalloc(&d_postGradient1, XSIZE*YSIZE*sizeof(float));
float *d_postGradient2 = NULL;
cudaMalloc(&d_postGradient2, XSIZE*YSIZE*sizeof(float));
float *d_postGradient3 = NULL;
cudaMalloc(&d_postGradient3, XSIZE*YSIZE*sizeof(float));
float *d_postSobel3LR = NULL;
cudaMalloc(&d_postSobel3LR, XSIZE*YSIZE*sizeof(float));
float *d_postSobel3UD = NULL;
cudaMalloc(&d_postSobel3UD, XSIZE*YSIZE*sizeof(float));
float *d_postSmooth31 = NULL;
cudaMalloc(&d_postSmooth31, XSIZE*YSIZE*sizeof(float));
float *d_output = NULL;
cudaMalloc(&d_output, XSIZE*YSIZE*sizeof(float));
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
CombineScreen<<<gridBlock,threadBlock>>>(d_postEdge1,d_postEdge2,d_postGradient1,d_postGradient2,d_postGradient3,d_postSobel3LR,d_postSobel3UD,d_postSmooth31,d_output);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
CombineScreen<<<gridBlock,threadBlock>>>(d_postEdge1,d_postEdge2,d_postGradient1,d_postGradient2,d_postGradient3,d_postSobel3LR,d_postSobel3UD,d_postSmooth31,d_output);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
CombineScreen<<<gridBlock,threadBlock>>>(d_postEdge1,d_postEdge2,d_postGradient1,d_postGradient2,d_postGradient3,d_postSobel3LR,d_postSobel3UD,d_postSmooth31,d_output);
cudaDeviceSynchronize();
}
cudaFree(d_postEdge1);
cudaFree(d_postEdge2);
cudaFree(d_postGradient1);
cudaFree(d_postGradient2);
cudaFree(d_postGradient3);
cudaFree(d_postSobel3LR);
cudaFree(d_postSobel3UD);
cudaFree(d_postSmooth31);
cudaFree(d_output);
}