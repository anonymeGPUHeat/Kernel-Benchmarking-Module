#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "calculate_correlation.cu"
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
float *corelation = NULL;
cudaMalloc(&corelation, XSIZE*YSIZE*sizeof(float));
float *miu_x = NULL;
cudaMalloc(&miu_x, XSIZE*YSIZE*sizeof(float));
float *miu_y = NULL;
cudaMalloc(&miu_y, XSIZE*YSIZE*sizeof(float));
float *stdx = NULL;
cudaMalloc(&stdx, XSIZE*YSIZE*sizeof(float));
float *stdy = NULL;
cudaMalloc(&stdy, XSIZE*YSIZE*sizeof(float));
int *ikj = NULL;
cudaMalloc(&ikj, XSIZE*YSIZE*sizeof(int));
float *dif_variance = NULL;
cudaMalloc(&dif_variance, XSIZE*YSIZE*sizeof(float));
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
calculate_correlation<<<gridBlock,threadBlock>>>(norm,corelation,miu_x,miu_y,stdx,stdy,ikj,dif_variance,max,sum,size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
calculate_correlation<<<gridBlock,threadBlock>>>(norm,corelation,miu_x,miu_y,stdx,stdy,ikj,dif_variance,max,sum,size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
calculate_correlation<<<gridBlock,threadBlock>>>(norm,corelation,miu_x,miu_y,stdx,stdy,ikj,dif_variance,max,sum,size);
cudaDeviceSynchronize();
}
cudaFree(norm);
cudaFree(corelation);
cudaFree(miu_x);
cudaFree(miu_y);
cudaFree(stdx);
cudaFree(stdy);
cudaFree(ikj);
cudaFree(dif_variance);
}