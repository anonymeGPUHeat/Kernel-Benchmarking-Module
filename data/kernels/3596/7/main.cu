#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "MHDComputedUy_CUDA3_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *FluxD = NULL;
cudaMalloc(&FluxD, XSIZE*YSIZE*sizeof(float));
float *FluxS1 = NULL;
cudaMalloc(&FluxS1, XSIZE*YSIZE*sizeof(float));
float *FluxS2 = NULL;
cudaMalloc(&FluxS2, XSIZE*YSIZE*sizeof(float));
float *FluxS3 = NULL;
cudaMalloc(&FluxS3, XSIZE*YSIZE*sizeof(float));
float *FluxTau = NULL;
cudaMalloc(&FluxTau, XSIZE*YSIZE*sizeof(float));
float *FluxBx = NULL;
cudaMalloc(&FluxBx, XSIZE*YSIZE*sizeof(float));
float *FluxBy = NULL;
cudaMalloc(&FluxBy, XSIZE*YSIZE*sizeof(float));
float *FluxBz = NULL;
cudaMalloc(&FluxBz, XSIZE*YSIZE*sizeof(float));
float *FluxPhi = NULL;
cudaMalloc(&FluxPhi, XSIZE*YSIZE*sizeof(float));
float *dUD = NULL;
cudaMalloc(&dUD, XSIZE*YSIZE*sizeof(float));
float *dUS1 = NULL;
cudaMalloc(&dUS1, XSIZE*YSIZE*sizeof(float));
float *dUS2 = NULL;
cudaMalloc(&dUS2, XSIZE*YSIZE*sizeof(float));
float *dUS3 = NULL;
cudaMalloc(&dUS3, XSIZE*YSIZE*sizeof(float));
float *dUTau = NULL;
cudaMalloc(&dUTau, XSIZE*YSIZE*sizeof(float));
float *dUBx = NULL;
cudaMalloc(&dUBx, XSIZE*YSIZE*sizeof(float));
float *dUBy = NULL;
cudaMalloc(&dUBy, XSIZE*YSIZE*sizeof(float));
float *dUBz = NULL;
cudaMalloc(&dUBz, XSIZE*YSIZE*sizeof(float));
float *dUPhi = NULL;
cudaMalloc(&dUPhi, XSIZE*YSIZE*sizeof(float));
float dtdx = 1;
int size = XSIZE*YSIZE;
int dim0 = 1;
int dim1 = 1;
int dim2 = 1;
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
MHDComputedUy_CUDA3_kernel<<<gridBlock,threadBlock>>>(FluxD,FluxS1,FluxS2,FluxS3,FluxTau,FluxBx,FluxBy,FluxBz,FluxPhi,dUD,dUS1,dUS2,dUS3,dUTau,dUBx,dUBy,dUBz,dUPhi,dtdx,size,dim0,dim1,dim2);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
MHDComputedUy_CUDA3_kernel<<<gridBlock,threadBlock>>>(FluxD,FluxS1,FluxS2,FluxS3,FluxTau,FluxBx,FluxBy,FluxBz,FluxPhi,dUD,dUS1,dUS2,dUS3,dUTau,dUBx,dUBy,dUBz,dUPhi,dtdx,size,dim0,dim1,dim2);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
MHDComputedUy_CUDA3_kernel<<<gridBlock,threadBlock>>>(FluxD,FluxS1,FluxS2,FluxS3,FluxTau,FluxBx,FluxBy,FluxBz,FluxPhi,dUD,dUS1,dUS2,dUS3,dUTau,dUBx,dUBy,dUBz,dUPhi,dtdx,size,dim0,dim1,dim2);
cudaDeviceSynchronize();
}
cudaFree(FluxD);
cudaFree(FluxS1);
cudaFree(FluxS2);
cudaFree(FluxS3);
cudaFree(FluxTau);
cudaFree(FluxBx);
cudaFree(FluxBy);
cudaFree(FluxBz);
cudaFree(FluxPhi);
cudaFree(dUD);
cudaFree(dUS1);
cudaFree(dUS2);
cudaFree(dUS3);
cudaFree(dUTau);
cudaFree(dUBx);
cudaFree(dUBy);
cudaFree(dUBz);
cudaFree(dUPhi);
}