#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "binning_mix.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *xd_real = NULL;
cudaMalloc(&xd_real, XSIZE*YSIZE*sizeof(float));
float *yd_real = NULL;
cudaMalloc(&yd_real, XSIZE*YSIZE*sizeof(float));
float *zd_real = NULL;
cudaMalloc(&zd_real, XSIZE*YSIZE*sizeof(float));
float *xd_sim = NULL;
cudaMalloc(&xd_sim, XSIZE*YSIZE*sizeof(float));
float *yd_sim = NULL;
cudaMalloc(&yd_sim, XSIZE*YSIZE*sizeof(float));
float *zd_sim = NULL;
cudaMalloc(&zd_sim, XSIZE*YSIZE*sizeof(float));
float *ZY = NULL;
cudaMalloc(&ZY, XSIZE*YSIZE*sizeof(float));
int lines_number_1 = 1;
int lines_number_2 = 1;
int points_per_degree = 1;
int number_of_degrees = 1;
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
binning_mix<<<gridBlock,threadBlock>>>(xd_real,yd_real,zd_real,xd_sim,yd_sim,zd_sim,ZY,lines_number_1,lines_number_2,points_per_degree,number_of_degrees);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
binning_mix<<<gridBlock,threadBlock>>>(xd_real,yd_real,zd_real,xd_sim,yd_sim,zd_sim,ZY,lines_number_1,lines_number_2,points_per_degree,number_of_degrees);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
binning_mix<<<gridBlock,threadBlock>>>(xd_real,yd_real,zd_real,xd_sim,yd_sim,zd_sim,ZY,lines_number_1,lines_number_2,points_per_degree,number_of_degrees);
cudaDeviceSynchronize();
}
cudaFree(xd_real);
cudaFree(yd_real);
cudaFree(zd_real);
cudaFree(xd_sim);
cudaFree(yd_sim);
cudaFree(zd_sim);
cudaFree(ZY);
}