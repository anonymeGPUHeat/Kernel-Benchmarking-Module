#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "jacobi_init.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int x_inner = 1;
const int y_inner = 1;
const int halo_depth = 1;
const double *density = NULL;
cudaMalloc(&density, XSIZE*YSIZE*sizeof(const double));
const double *energy = NULL;
cudaMalloc(&energy, XSIZE*YSIZE*sizeof(const double));
const double rx = 1;
const double ry = 1;
double *kx = NULL;
cudaMalloc(&kx, XSIZE*YSIZE*sizeof(double));
double *ky = NULL;
cudaMalloc(&ky, XSIZE*YSIZE*sizeof(double));
double *u0 = NULL;
cudaMalloc(&u0, XSIZE*YSIZE*sizeof(double));
double *u = NULL;
cudaMalloc(&u, XSIZE*YSIZE*sizeof(double));
const int coefficient = 1;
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
jacobi_init<<<gridBlock,threadBlock>>>(x_inner,y_inner,halo_depth,density,energy,rx,ry,kx,ky,u0,u,coefficient);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
jacobi_init<<<gridBlock,threadBlock>>>(x_inner,y_inner,halo_depth,density,energy,rx,ry,kx,ky,u0,u,coefficient);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
jacobi_init<<<gridBlock,threadBlock>>>(x_inner,y_inner,halo_depth,density,energy,rx,ry,kx,ky,u0,u,coefficient);
cudaDeviceSynchronize();
}
cudaFree(density);
cudaFree(energy);
cudaFree(kx);
cudaFree(ky);
cudaFree(u0);
cudaFree(u);
}