#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "geometricDOF.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *Qi_gdof = NULL;
cudaMalloc(&Qi_gdof, XSIZE*YSIZE*sizeof(float));
float4 *positions = NULL;
cudaMalloc(&positions, XSIZE*YSIZE*sizeof(float4));
float *masses = NULL;
cudaMalloc(&masses, XSIZE*YSIZE*sizeof(float));
int *blocknums = NULL;
cudaMalloc(&blocknums, XSIZE*YSIZE*sizeof(int));
int *blocksizes = NULL;
cudaMalloc(&blocksizes, XSIZE*YSIZE*sizeof(int));
int largestsize = XSIZE*YSIZE;
float *norm = NULL;
cudaMalloc(&norm, XSIZE*YSIZE*sizeof(float));
float *pos_center = NULL;
cudaMalloc(&pos_center, XSIZE*YSIZE*sizeof(float));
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
geometricDOF<<<gridBlock,threadBlock>>>(Qi_gdof,positions,masses,blocknums,blocksizes,largestsize,norm,pos_center);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
geometricDOF<<<gridBlock,threadBlock>>>(Qi_gdof,positions,masses,blocknums,blocksizes,largestsize,norm,pos_center);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
geometricDOF<<<gridBlock,threadBlock>>>(Qi_gdof,positions,masses,blocknums,blocksizes,largestsize,norm,pos_center);
cudaDeviceSynchronize();
}
cudaFree(Qi_gdof);
cudaFree(positions);
cudaFree(masses);
cudaFree(blocknums);
cudaFree(blocksizes);
cudaFree(norm);
cudaFree(pos_center);
}