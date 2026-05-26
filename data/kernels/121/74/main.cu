#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kSparseDot.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int m = 2;
int n = XSIZE*YSIZE;
int k = 1;
float *data = NULL;
cudaMalloc(&data, XSIZE*YSIZE*sizeof(float));
int *indptr = NULL;
cudaMalloc(&indptr, XSIZE*YSIZE*sizeof(int));
int *indices = NULL;
cudaMalloc(&indices, XSIZE*YSIZE*sizeof(int));
float *dense_data = NULL;
cudaMalloc(&dense_data, XSIZE*YSIZE*sizeof(float));
float *target = NULL;
cudaMalloc(&target, XSIZE*YSIZE*sizeof(float));
float beta = 2;
float alpha = 2;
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
kSparseDot<<<gridBlock,threadBlock>>>(m,n,k,data,indptr,indices,dense_data,target,beta,alpha);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kSparseDot<<<gridBlock,threadBlock>>>(m,n,k,data,indptr,indices,dense_data,target,beta,alpha);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kSparseDot<<<gridBlock,threadBlock>>>(m,n,k,data,indptr,indices,dense_data,target,beta,alpha);
cudaDeviceSynchronize();
}
cudaFree(data);
cudaFree(indptr);
cudaFree(indices);
cudaFree(dense_data);
cudaFree(target);
}