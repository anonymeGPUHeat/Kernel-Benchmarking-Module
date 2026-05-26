#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "applyNormSum.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *dMap = NULL;
cudaMalloc(&dMap, XSIZE*YSIZE*sizeof(double));
double *dSupFeature = NULL;
cudaMalloc(&dSupFeature, XSIZE*YSIZE*sizeof(double));
double *dMaxSupFeature = NULL;
cudaMalloc(&dMaxSupFeature, XSIZE*YSIZE*sizeof(double));
double *dMeanSupFeature = NULL;
cudaMalloc(&dMeanSupFeature, XSIZE*YSIZE*sizeof(double));
double *dInfFeature = NULL;
cudaMalloc(&dInfFeature, XSIZE*YSIZE*sizeof(double));
double *dMaxInfFeature = NULL;
cudaMalloc(&dMaxInfFeature, XSIZE*YSIZE*sizeof(double));
double *dMeanInfFeature = NULL;
cudaMalloc(&dMeanInfFeature, XSIZE*YSIZE*sizeof(double));
int dSize = XSIZE*YSIZE;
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
applyNormSum<<<gridBlock,threadBlock>>>(dMap,dSupFeature,dMaxSupFeature,dMeanSupFeature,dInfFeature,dMaxInfFeature,dMeanInfFeature,dSize);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
applyNormSum<<<gridBlock,threadBlock>>>(dMap,dSupFeature,dMaxSupFeature,dMeanSupFeature,dInfFeature,dMaxInfFeature,dMeanInfFeature,dSize);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
applyNormSum<<<gridBlock,threadBlock>>>(dMap,dSupFeature,dMaxSupFeature,dMeanSupFeature,dInfFeature,dMaxInfFeature,dMeanInfFeature,dSize);
cudaDeviceSynchronize();
}
cudaFree(dMap);
cudaFree(dSupFeature);
cudaFree(dMaxSupFeature);
cudaFree(dMeanSupFeature);
cudaFree(dInfFeature);
cudaFree(dMaxInfFeature);
cudaFree(dMeanInfFeature);
}