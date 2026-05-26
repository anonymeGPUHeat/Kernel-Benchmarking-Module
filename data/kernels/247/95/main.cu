#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "k_copy_reshape_rowmajor.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
unsigned int numEls = 1;
unsigned int a_nd = 1;
const float *a_data = NULL;
cudaMalloc(&a_data, XSIZE*YSIZE*sizeof(const float));
const int *a_dim = NULL;
cudaMalloc(&a_dim, XSIZE*YSIZE*sizeof(const int));
const int *a_str = NULL;
cudaMalloc(&a_str, XSIZE*YSIZE*sizeof(const int));
unsigned int z_nd = 1;
float *z_data = NULL;
cudaMalloc(&z_data, XSIZE*YSIZE*sizeof(float));
const int *z_dim = NULL;
cudaMalloc(&z_dim, XSIZE*YSIZE*sizeof(const int));
const int *z_str = NULL;
cudaMalloc(&z_str, XSIZE*YSIZE*sizeof(const int));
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
k_copy_reshape_rowmajor<<<gridBlock,threadBlock>>>(numEls,a_nd,a_data,a_dim,a_str,z_nd,z_data,z_dim,z_str);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
k_copy_reshape_rowmajor<<<gridBlock,threadBlock>>>(numEls,a_nd,a_data,a_dim,a_str,z_nd,z_data,z_dim,z_str);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
k_copy_reshape_rowmajor<<<gridBlock,threadBlock>>>(numEls,a_nd,a_data,a_dim,a_str,z_nd,z_data,z_dim,z_str);
cudaDeviceSynchronize();
}
cudaFree(a_data);
cudaFree(a_dim);
cudaFree(a_str);
cudaFree(z_data);
cudaFree(z_dim);
cudaFree(z_str);
}