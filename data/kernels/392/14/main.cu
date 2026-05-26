#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "final_map_index_to_prefix.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
uint8_t *hashes = NULL;
cudaMalloc(&hashes, XSIZE*YSIZE*sizeof(uint8_t));
uint32_t *sort_indices = NULL;
cudaMalloc(&sort_indices, XSIZE*YSIZE*sizeof(uint32_t));
uint32_t *off_map = NULL;
cudaMalloc(&off_map, XSIZE*YSIZE*sizeof(uint32_t));
uint32_t *comb_count = NULL;
cudaMalloc(&comb_count, XSIZE*YSIZE*sizeof(uint32_t));
uint32_t *comb_sum = NULL;
cudaMalloc(&comb_sum, XSIZE*YSIZE*sizeof(uint32_t));
uint32_t *comb_prefix = NULL;
cudaMalloc(&comb_prefix, XSIZE*YSIZE*sizeof(uint32_t));
uint32_t r = 1;
uint32_t size = XSIZE*YSIZE;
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
final_map_index_to_prefix<<<gridBlock,threadBlock>>>(hashes,sort_indices,off_map,comb_count,comb_sum,comb_prefix,r,size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
final_map_index_to_prefix<<<gridBlock,threadBlock>>>(hashes,sort_indices,off_map,comb_count,comb_sum,comb_prefix,r,size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
final_map_index_to_prefix<<<gridBlock,threadBlock>>>(hashes,sort_indices,off_map,comb_count,comb_sum,comb_prefix,r,size);
cudaDeviceSynchronize();
}
cudaFree(hashes);
cudaFree(sort_indices);
cudaFree(off_map);
cudaFree(comb_count);
cudaFree(comb_sum);
cudaFree(comb_prefix);
}