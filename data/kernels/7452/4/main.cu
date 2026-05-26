#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "calculateFeatureDifference.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *templateFeatures = NULL;
cudaMalloc(&templateFeatures, XSIZE*YSIZE*sizeof(float));
int colNumberM = 1;
int rowNumberN = 1;
float *l1SumTable = NULL;
cudaMalloc(&l1SumTable, XSIZE*YSIZE*sizeof(float));
float *l2SumTable = NULL;
cudaMalloc(&l2SumTable, XSIZE*YSIZE*sizeof(float));
float *lxSumTable = NULL;
cudaMalloc(&lxSumTable, XSIZE*YSIZE*sizeof(float));
float *lySumTable = NULL;
cudaMalloc(&lySumTable, XSIZE*YSIZE*sizeof(float));
int Kx = 1;
int Ky = 1;
float *differences = NULL;
cudaMalloc(&differences, XSIZE*YSIZE*sizeof(float));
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
calculateFeatureDifference<<<gridBlock,threadBlock>>>(templateFeatures,colNumberM,rowNumberN,l1SumTable,l2SumTable,lxSumTable,lySumTable,Kx,Ky,differences);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
calculateFeatureDifference<<<gridBlock,threadBlock>>>(templateFeatures,colNumberM,rowNumberN,l1SumTable,l2SumTable,lxSumTable,lySumTable,Kx,Ky,differences);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
calculateFeatureDifference<<<gridBlock,threadBlock>>>(templateFeatures,colNumberM,rowNumberN,l1SumTable,l2SumTable,lxSumTable,lySumTable,Kx,Ky,differences);
cudaDeviceSynchronize();
}
cudaFree(templateFeatures);
cudaFree(l1SumTable);
cudaFree(l2SumTable);
cudaFree(lxSumTable);
cudaFree(lySumTable);
cudaFree(differences);
}