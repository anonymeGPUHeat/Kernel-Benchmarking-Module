#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "pos_update.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int nx = 1;
int ny = 1;
double dt = 1;
double *d_z = NULL;
cudaMalloc(&d_z, XSIZE*YSIZE*sizeof(double));
double *d_v = NULL;
cudaMalloc(&d_v, XSIZE*YSIZE*sizeof(double));
double *d_a = NULL;
cudaMalloc(&d_a, XSIZE*YSIZE*sizeof(double));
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
pos_update<<<gridBlock,threadBlock>>>(nx,ny,dt,d_z,d_v,d_a);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
pos_update<<<gridBlock,threadBlock>>>(nx,ny,dt,d_z,d_v,d_a);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
pos_update<<<gridBlock,threadBlock>>>(nx,ny,dt,d_z,d_v,d_a);
cudaDeviceSynchronize();
}
cudaFree(d_z);
cudaFree(d_v);
cudaFree(d_a);
}