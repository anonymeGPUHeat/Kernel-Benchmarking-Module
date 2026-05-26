#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "findIDInConvoyDevice.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
Convoy *d_convoy = NULL;
cudaMalloc(&d_convoy, XSIZE*YSIZE*sizeof(Convoy));
int *d_IDIncluded = NULL;
cudaMalloc(&d_IDIncluded, XSIZE*YSIZE*sizeof(int));
int id1 = 1;
int id2 = 1;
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
findIDInConvoyDevice<<<gridBlock,threadBlock>>>(d_convoy,d_IDIncluded,id1,id2);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
findIDInConvoyDevice<<<gridBlock,threadBlock>>>(d_convoy,d_IDIncluded,id1,id2);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
findIDInConvoyDevice<<<gridBlock,threadBlock>>>(d_convoy,d_IDIncluded,id1,id2);
cudaDeviceSynchronize();
}
cudaFree(d_convoy);
cudaFree(d_IDIncluded);
}