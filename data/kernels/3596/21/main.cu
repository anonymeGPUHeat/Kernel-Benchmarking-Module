#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "HydroUpdatePrim_CUDA3_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *Rho = NULL;
cudaMalloc(&Rho, XSIZE*YSIZE*sizeof(float));
float *Vx = NULL;
cudaMalloc(&Vx, XSIZE*YSIZE*sizeof(float));
float *Vy = NULL;
cudaMalloc(&Vy, XSIZE*YSIZE*sizeof(float));
float *Vz = NULL;
cudaMalloc(&Vz, XSIZE*YSIZE*sizeof(float));
float *Etot = NULL;
cudaMalloc(&Etot, XSIZE*YSIZE*sizeof(float));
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
float dt = 1;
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
HydroUpdatePrim_CUDA3_kernel<<<gridBlock,threadBlock>>>(Rho,Vx,Vy,Vz,Etot,dUD,dUS1,dUS2,dUS3,dUTau,dt,size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
HydroUpdatePrim_CUDA3_kernel<<<gridBlock,threadBlock>>>(Rho,Vx,Vy,Vz,Etot,dUD,dUS1,dUS2,dUS3,dUTau,dt,size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
HydroUpdatePrim_CUDA3_kernel<<<gridBlock,threadBlock>>>(Rho,Vx,Vy,Vz,Etot,dUD,dUS1,dUS2,dUS3,dUTau,dt,size);
cudaDeviceSynchronize();
}
cudaFree(Rho);
cudaFree(Vx);
cudaFree(Vy);
cudaFree(Vz);
cudaFree(Etot);
cudaFree(dUD);
cudaFree(dUS1);
cudaFree(dUS2);
cudaFree(dUS3);
cudaFree(dUTau);
}