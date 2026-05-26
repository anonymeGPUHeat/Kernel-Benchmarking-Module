#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "prop_gpu.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *p0 = NULL;
cudaMalloc(&p0, XSIZE*YSIZE*sizeof(float));
float *p1 = NULL;
cudaMalloc(&p1, XSIZE*YSIZE*sizeof(float));
float *vel = NULL;
cudaMalloc(&vel, XSIZE*YSIZE*sizeof(float));
float *coeffs = NULL;
cudaMalloc(&coeffs, XSIZE*YSIZE*sizeof(float));
int _nx = 1;
int _ny = 1;
int _nz = 1;
int _n12 = 1;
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
prop_gpu<<<gridBlock,threadBlock>>>(p0,p1,vel,coeffs,_nx,_ny,_nz,_n12);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
prop_gpu<<<gridBlock,threadBlock>>>(p0,p1,vel,coeffs,_nx,_ny,_nz,_n12);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
prop_gpu<<<gridBlock,threadBlock>>>(p0,p1,vel,coeffs,_nx,_ny,_nz,_n12);
cudaDeviceSynchronize();
}
cudaFree(p0);
cudaFree(p1);
cudaFree(vel);
cudaFree(coeffs);
}