#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "set_row_perm.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *d_bin_size = NULL;
cudaMalloc(&d_bin_size, XSIZE*YSIZE*sizeof(int));
int *d_bin_offset = NULL;
cudaMalloc(&d_bin_offset, XSIZE*YSIZE*sizeof(int));
int *d_max_row_nz = NULL;
cudaMalloc(&d_max_row_nz, XSIZE*YSIZE*sizeof(int));
int *d_row_perm = NULL;
cudaMalloc(&d_row_perm, XSIZE*YSIZE*sizeof(int));
int M = 2;
int min = 1;
int mmin = 1;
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
set_row_perm<<<gridBlock,threadBlock>>>(d_bin_size,d_bin_offset,d_max_row_nz,d_row_perm,M,min,mmin);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
set_row_perm<<<gridBlock,threadBlock>>>(d_bin_size,d_bin_offset,d_max_row_nz,d_row_perm,M,min,mmin);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
set_row_perm<<<gridBlock,threadBlock>>>(d_bin_size,d_bin_offset,d_max_row_nz,d_row_perm,M,min,mmin);
cudaDeviceSynchronize();
}
cudaFree(d_bin_size);
cudaFree(d_bin_offset);
cudaFree(d_max_row_nz);
cudaFree(d_row_perm);
}