#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *Dens = NULL;
cudaMalloc(&Dens, XSIZE*YSIZE*sizeof(double));
double *VradInt = NULL;
cudaMalloc(&VradInt, XSIZE*YSIZE*sizeof(double));
double *VthetaInt = NULL;
cudaMalloc(&VthetaInt, XSIZE*YSIZE*sizeof(double));
double *TemperInt = NULL;
cudaMalloc(&TemperInt, XSIZE*YSIZE*sizeof(double));
int nrad = 1;
int nsec = 1;
double *invdiffRmed = NULL;
cudaMalloc(&invdiffRmed, XSIZE*YSIZE*sizeof(double));
double *invdiffRsup = NULL;
cudaMalloc(&invdiffRsup, XSIZE*YSIZE*sizeof(double));
double *DensInt = NULL;
cudaMalloc(&DensInt, XSIZE*YSIZE*sizeof(double));
int Adiabatic = 1;
double *Rmed = NULL;
cudaMalloc(&Rmed, XSIZE*YSIZE*sizeof(double));
double dt = 1;
double *VradNew = NULL;
cudaMalloc(&VradNew, XSIZE*YSIZE*sizeof(double));
double *VthetaNew = NULL;
cudaMalloc(&VthetaNew, XSIZE*YSIZE*sizeof(double));
double *Energy = NULL;
cudaMalloc(&Energy, XSIZE*YSIZE*sizeof(double));
double *EnergyInt = NULL;
cudaMalloc(&EnergyInt, XSIZE*YSIZE*sizeof(double));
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
kernel<<<gridBlock,threadBlock>>>(Dens,VradInt,VthetaInt,TemperInt,nrad,nsec,invdiffRmed,invdiffRsup,DensInt,Adiabatic,Rmed,dt,VradNew,VthetaNew,Energy,EnergyInt);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel<<<gridBlock,threadBlock>>>(Dens,VradInt,VthetaInt,TemperInt,nrad,nsec,invdiffRmed,invdiffRsup,DensInt,Adiabatic,Rmed,dt,VradNew,VthetaNew,Energy,EnergyInt);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel<<<gridBlock,threadBlock>>>(Dens,VradInt,VthetaInt,TemperInt,nrad,nsec,invdiffRmed,invdiffRsup,DensInt,Adiabatic,Rmed,dt,VradNew,VthetaNew,Energy,EnergyInt);
cudaDeviceSynchronize();
}
cudaFree(Dens);
cudaFree(VradInt);
cudaFree(VthetaInt);
cudaFree(TemperInt);
cudaFree(invdiffRmed);
cudaFree(invdiffRsup);
cudaFree(DensInt);
cudaFree(Rmed);
cudaFree(VradNew);
cudaFree(VthetaNew);
cudaFree(Energy);
cudaFree(EnergyInt);
}