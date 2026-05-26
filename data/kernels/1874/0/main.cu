#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "initDeviceMemory.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int nbrOfGrids = 1;
double *d_u1 = NULL;
cudaMalloc(&d_u1, XSIZE*YSIZE*sizeof(double));
double *d_u2 = NULL;
cudaMalloc(&d_u2, XSIZE*YSIZE*sizeof(double));
double *d_u3 = NULL;
cudaMalloc(&d_u3, XSIZE*YSIZE*sizeof(double));
double *d_vol = NULL;
cudaMalloc(&d_vol, XSIZE*YSIZE*sizeof(double));
double *d_h = NULL;
cudaMalloc(&d_h, XSIZE*YSIZE*sizeof(double));
double *d_length = NULL;
cudaMalloc(&d_length, XSIZE*YSIZE*sizeof(double));
double *d_gama = NULL;
cudaMalloc(&d_gama, XSIZE*YSIZE*sizeof(double));
double *d_cfl = NULL;
cudaMalloc(&d_cfl, XSIZE*YSIZE*sizeof(double));
double *d_nu = NULL;
cudaMalloc(&d_nu, XSIZE*YSIZE*sizeof(double));
double *d_tau = NULL;
cudaMalloc(&d_tau, XSIZE*YSIZE*sizeof(double));
double *d_cMax = NULL;
cudaMalloc(&d_cMax, XSIZE*YSIZE*sizeof(double));
double *d_t = NULL;
cudaMalloc(&d_t, XSIZE*YSIZE*sizeof(double));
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
initDeviceMemory<<<gridBlock,threadBlock>>>(nbrOfGrids,d_u1,d_u2,d_u3,d_vol,d_h,d_length,d_gama,d_cfl,d_nu,d_tau,d_cMax,d_t);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
initDeviceMemory<<<gridBlock,threadBlock>>>(nbrOfGrids,d_u1,d_u2,d_u3,d_vol,d_h,d_length,d_gama,d_cfl,d_nu,d_tau,d_cMax,d_t);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
initDeviceMemory<<<gridBlock,threadBlock>>>(nbrOfGrids,d_u1,d_u2,d_u3,d_vol,d_h,d_length,d_gama,d_cfl,d_nu,d_tau,d_cMax,d_t);
cudaDeviceSynchronize();
}
cudaFree(d_u1);
cudaFree(d_u2);
cudaFree(d_u3);
cudaFree(d_vol);
cudaFree(d_h);
cudaFree(d_length);
cudaFree(d_gama);
cudaFree(d_cfl);
cudaFree(d_nu);
cudaFree(d_tau);
cudaFree(d_cMax);
cudaFree(d_t);
}