#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "calculate_IMC.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *norm = NULL;
cudaMalloc(&norm, XSIZE*YSIZE*sizeof(float));
float *IMC = NULL;
cudaMalloc(&IMC, XSIZE*YSIZE*sizeof(float));
float *HX = NULL;
cudaMalloc(&HX, XSIZE*YSIZE*sizeof(float));
float *HY = NULL;
cudaMalloc(&HY, XSIZE*YSIZE*sizeof(float));
float *entropy = NULL;
cudaMalloc(&entropy, XSIZE*YSIZE*sizeof(float));
float *px = NULL;
cudaMalloc(&px, XSIZE*YSIZE*sizeof(float));
float *py = NULL;
cudaMalloc(&py, XSIZE*YSIZE*sizeof(float));
float *HXY = NULL;
cudaMalloc(&HXY, XSIZE*YSIZE*sizeof(float));
int max = 1;
float sum = 1;
int size = XSIZE*YSIZE;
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
calculate_IMC<<<gridBlock,threadBlock>>>(norm,IMC,HX,HY,entropy,px,py,HXY,max,sum,size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
calculate_IMC<<<gridBlock,threadBlock>>>(norm,IMC,HX,HY,entropy,px,py,HXY,max,sum,size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
calculate_IMC<<<gridBlock,threadBlock>>>(norm,IMC,HX,HY,entropy,px,py,HXY,max,sum,size);
cudaDeviceSynchronize();
}
cudaFree(norm);
cudaFree(IMC);
cudaFree(HX);
cudaFree(HY);
cudaFree(entropy);
cudaFree(px);
cudaFree(py);
cudaFree(HXY);
}