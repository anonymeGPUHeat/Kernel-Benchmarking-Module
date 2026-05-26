#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "scatter.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
unsigned int *d_inVals = NULL;
cudaMalloc(&d_inVals, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_outVals = NULL;
cudaMalloc(&d_outVals, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_inPos = NULL;
cudaMalloc(&d_inPos, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_outPos = NULL;
cudaMalloc(&d_outPos, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_zerosScan = NULL;
cudaMalloc(&d_zerosScan, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_onesScan = NULL;
cudaMalloc(&d_onesScan, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_zerosPredicate = NULL;
cudaMalloc(&d_zerosPredicate, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_onesPredicate = NULL;
cudaMalloc(&d_onesPredicate, XSIZE*YSIZE*sizeof(unsigned int));
size_t n = XSIZE*YSIZE;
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
scatter<<<gridBlock,threadBlock>>>(d_inVals,d_outVals,d_inPos,d_outPos,d_zerosScan,d_onesScan,d_zerosPredicate,d_onesPredicate,n);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
scatter<<<gridBlock,threadBlock>>>(d_inVals,d_outVals,d_inPos,d_outPos,d_zerosScan,d_onesScan,d_zerosPredicate,d_onesPredicate,n);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
scatter<<<gridBlock,threadBlock>>>(d_inVals,d_outVals,d_inPos,d_outPos,d_zerosScan,d_onesScan,d_zerosPredicate,d_onesPredicate,n);
cudaDeviceSynchronize();
}
cudaFree(d_inVals);
cudaFree(d_outVals);
cudaFree(d_inPos);
cudaFree(d_outPos);
cudaFree(d_zerosScan);
cudaFree(d_onesScan);
cudaFree(d_zerosPredicate);
cudaFree(d_onesPredicate);
}