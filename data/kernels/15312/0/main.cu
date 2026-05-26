#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "updateEigenValue.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *d_rowPtr = NULL;
cudaMalloc(&d_rowPtr, XSIZE*YSIZE*sizeof(int));
int *d_col = NULL;
cudaMalloc(&d_col, XSIZE*YSIZE*sizeof(int));
float *d_val = NULL;
cudaMalloc(&d_val, XSIZE*YSIZE*sizeof(float));
float *d_b = NULL;
cudaMalloc(&d_b, XSIZE*YSIZE*sizeof(float));
float *d_temp = NULL;
cudaMalloc(&d_temp, XSIZE*YSIZE*sizeof(float));
float *d_normAb = NULL;
cudaMalloc(&d_normAb, XSIZE*YSIZE*sizeof(float));
float *d_alpha1 = NULL;
cudaMalloc(&d_alpha1, XSIZE*YSIZE*sizeof(float));
float *d_alpha2 = NULL;
cudaMalloc(&d_alpha2, XSIZE*YSIZE*sizeof(float));
int n = XSIZE*YSIZE;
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
updateEigenValue<<<gridBlock,threadBlock>>>(d_rowPtr,d_col,d_val,d_b,d_temp,d_normAb,d_alpha1,d_alpha2,n);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
updateEigenValue<<<gridBlock,threadBlock>>>(d_rowPtr,d_col,d_val,d_b,d_temp,d_normAb,d_alpha1,d_alpha2,n);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
updateEigenValue<<<gridBlock,threadBlock>>>(d_rowPtr,d_col,d_val,d_b,d_temp,d_normAb,d_alpha1,d_alpha2,n);
cudaDeviceSynchronize();
}
cudaFree(d_rowPtr);
cudaFree(d_col);
cudaFree(d_val);
cudaFree(d_b);
cudaFree(d_temp);
cudaFree(d_normAb);
cudaFree(d_alpha1);
cudaFree(d_alpha2);
}