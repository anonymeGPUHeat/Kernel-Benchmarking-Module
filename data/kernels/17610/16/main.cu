#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "sortAtomsGenCellListsAlt.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
unsigned int natoms = 1;
const float4 *xyzr_d = NULL;
cudaMalloc(&xyzr_d, XSIZE*YSIZE*sizeof(const float4));
const float4 *color_d = NULL;
cudaMalloc(&color_d, XSIZE*YSIZE*sizeof(const float4));
const unsigned int *atomIndex_d = NULL;
cudaMalloc(&atomIndex_d, XSIZE*YSIZE*sizeof(const unsigned int));
unsigned int *sorted_atomIndex_d = NULL;
cudaMalloc(&sorted_atomIndex_d, XSIZE*YSIZE*sizeof(unsigned int));
const unsigned int *atomHash_d = NULL;
cudaMalloc(&atomHash_d, XSIZE*YSIZE*sizeof(const unsigned int));
float4 *sorted_xyzr_d = NULL;
cudaMalloc(&sorted_xyzr_d, XSIZE*YSIZE*sizeof(float4));
float4 *sorted_color_d = NULL;
cudaMalloc(&sorted_color_d, XSIZE*YSIZE*sizeof(float4));
uint2 *cellStartEnd_d = NULL;
cudaMalloc(&cellStartEnd_d, XSIZE*YSIZE*sizeof(uint2));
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
sortAtomsGenCellListsAlt<<<gridBlock,threadBlock>>>(natoms,xyzr_d,color_d,atomIndex_d,sorted_atomIndex_d,atomHash_d,sorted_xyzr_d,sorted_color_d,cellStartEnd_d);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
sortAtomsGenCellListsAlt<<<gridBlock,threadBlock>>>(natoms,xyzr_d,color_d,atomIndex_d,sorted_atomIndex_d,atomHash_d,sorted_xyzr_d,sorted_color_d,cellStartEnd_d);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
sortAtomsGenCellListsAlt<<<gridBlock,threadBlock>>>(natoms,xyzr_d,color_d,atomIndex_d,sorted_atomIndex_d,atomHash_d,sorted_xyzr_d,sorted_color_d,cellStartEnd_d);
cudaDeviceSynchronize();
}
cudaFree(xyzr_d);
cudaFree(color_d);
cudaFree(atomIndex_d);
cudaFree(sorted_atomIndex_d);
cudaFree(atomHash_d);
cudaFree(sorted_xyzr_d);
cudaFree(sorted_color_d);
cudaFree(cellStartEnd_d);
}