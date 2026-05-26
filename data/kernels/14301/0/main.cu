#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernelKNNshared.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float *g_uquery = NULL;
cudaMalloc(&g_uquery, XSIZE*YSIZE*sizeof(const float));
const float *g_vpointset = NULL;
cudaMalloc(&g_vpointset, XSIZE*YSIZE*sizeof(const float));
int *g_indexes = NULL;
cudaMalloc(&g_indexes, XSIZE*YSIZE*sizeof(int));
float *g_distances = NULL;
cudaMalloc(&g_distances, XSIZE*YSIZE*sizeof(float));
const int pointdim = 1;
const int triallength = 1;
const int signallength = 1;
const int kth = 1;
const int exclude = 1;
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
kernelKNNshared<<<gridBlock,threadBlock>>>(g_uquery,g_vpointset,g_indexes,g_distances,pointdim,triallength,signallength,kth,exclude);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernelKNNshared<<<gridBlock,threadBlock>>>(g_uquery,g_vpointset,g_indexes,g_distances,pointdim,triallength,signallength,kth,exclude);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernelKNNshared<<<gridBlock,threadBlock>>>(g_uquery,g_vpointset,g_indexes,g_distances,pointdim,triallength,signallength,kth,exclude);
cudaDeviceSynchronize();
}
cudaFree(g_uquery);
cudaFree(g_vpointset);
cudaFree(g_indexes);
cudaFree(g_distances);
}