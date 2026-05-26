#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "count_uncovered_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
size_t batch_size = XSIZE*YSIZE;
size_t num_nodes = 1;
uint32_t *d_rrr_index = NULL;
cudaMalloc(&d_rrr_index, XSIZE*YSIZE*sizeof(uint32_t));
uint32_t *d_rrr_sets = NULL;
cudaMalloc(&d_rrr_sets, XSIZE*YSIZE*sizeof(uint32_t));
char *d_mask = NULL;
cudaMalloc(&d_mask, XSIZE*YSIZE*sizeof(char));
uint32_t *d_counters = NULL;
cudaMalloc(&d_counters, XSIZE*YSIZE*sizeof(uint32_t));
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
count_uncovered_kernel<<<gridBlock,threadBlock>>>(batch_size,num_nodes,d_rrr_index,d_rrr_sets,d_mask,d_counters);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
count_uncovered_kernel<<<gridBlock,threadBlock>>>(batch_size,num_nodes,d_rrr_index,d_rrr_sets,d_mask,d_counters);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
count_uncovered_kernel<<<gridBlock,threadBlock>>>(batch_size,num_nodes,d_rrr_index,d_rrr_sets,d_mask,d_counters);
cudaDeviceSynchronize();
}
cudaFree(d_rrr_index);
cudaFree(d_rrr_sets);
cudaFree(d_mask);
cudaFree(d_counters);
}