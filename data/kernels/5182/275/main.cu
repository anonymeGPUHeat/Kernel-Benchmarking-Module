#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "NN_naive.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *A = NULL;
cudaMalloc(&A, XSIZE*YSIZE*sizeof(float));
int colsA = 1;
int sizeA = XSIZE*YSIZE;
float *B = NULL;
cudaMalloc(&B, XSIZE*YSIZE*sizeof(float));
int colsB = 1;
int numsB = 1;
int dim = 2;
float *idx = NULL;
cudaMalloc(&idx, XSIZE*YSIZE*sizeof(float));
float *dist = NULL;
cudaMalloc(&dist, XSIZE*YSIZE*sizeof(float));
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
NN_naive<<<gridBlock,threadBlock>>>(A,colsA,sizeA,B,colsB,numsB,dim,idx,dist);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
NN_naive<<<gridBlock,threadBlock>>>(A,colsA,sizeA,B,colsB,numsB,dim,idx,dist);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
NN_naive<<<gridBlock,threadBlock>>>(A,colsA,sizeA,B,colsB,numsB,dim,idx,dist);
cudaDeviceSynchronize();
}
cudaFree(A);
cudaFree(B);
cudaFree(idx);
cudaFree(dist);
}