#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "assembleBinBlockCSRKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const unsigned matrix_size = 1;
const float *diagonal_blks = NULL;
cudaMalloc(&diagonal_blks, XSIZE*YSIZE*sizeof(const float));
const float *nondiagonal_blks = NULL;
cudaMalloc(&nondiagonal_blks, XSIZE*YSIZE*sizeof(const float));
const int *csr_rowptr = NULL;
cudaMalloc(&csr_rowptr, XSIZE*YSIZE*sizeof(const int));
const unsigned *blkrow_offset = NULL;
cudaMalloc(&blkrow_offset, XSIZE*YSIZE*sizeof(const unsigned));
float *JtJ_data = NULL;
cudaMalloc(&JtJ_data, XSIZE*YSIZE*sizeof(float));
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
assembleBinBlockCSRKernel<<<gridBlock,threadBlock>>>(matrix_size,diagonal_blks,nondiagonal_blks,csr_rowptr,blkrow_offset,JtJ_data);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
assembleBinBlockCSRKernel<<<gridBlock,threadBlock>>>(matrix_size,diagonal_blks,nondiagonal_blks,csr_rowptr,blkrow_offset,JtJ_data);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
assembleBinBlockCSRKernel<<<gridBlock,threadBlock>>>(matrix_size,diagonal_blks,nondiagonal_blks,csr_rowptr,blkrow_offset,JtJ_data);
cudaDeviceSynchronize();
}
cudaFree(diagonal_blks);
cudaFree(nondiagonal_blks);
cudaFree(csr_rowptr);
cudaFree(blkrow_offset);
cudaFree(JtJ_data);
}