#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "find_all_sums_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
bool *mask = NULL;
cudaMalloc(&mask, XSIZE*YSIZE*sizeof(bool));
double *node_weight = NULL;
cudaMalloc(&node_weight, XSIZE*YSIZE*sizeof(double));
int *neighbor = NULL;
cudaMalloc(&neighbor, XSIZE*YSIZE*sizeof(int));
int *neighbor_start = NULL;
cudaMalloc(&neighbor_start, XSIZE*YSIZE*sizeof(int));
double *neighbor_accum_weight_result = NULL;
cudaMalloc(&neighbor_accum_weight_result, XSIZE*YSIZE*sizeof(double));
double *sum_weight_result = NULL;
cudaMalloc(&sum_weight_result, XSIZE*YSIZE*sizeof(double));
int width = XSIZE;
int height = YSIZE;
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
find_all_sums_kernel<<<gridBlock,threadBlock>>>(mask,node_weight,neighbor,neighbor_start,neighbor_accum_weight_result,sum_weight_result,width,height);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
find_all_sums_kernel<<<gridBlock,threadBlock>>>(mask,node_weight,neighbor,neighbor_start,neighbor_accum_weight_result,sum_weight_result,width,height);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
find_all_sums_kernel<<<gridBlock,threadBlock>>>(mask,node_weight,neighbor,neighbor_start,neighbor_accum_weight_result,sum_weight_result,width,height);
cudaDeviceSynchronize();
}
cudaFree(mask);
cudaFree(node_weight);
cudaFree(neighbor);
cudaFree(neighbor_start);
cudaFree(neighbor_accum_weight_result);
cudaFree(sum_weight_result);
}