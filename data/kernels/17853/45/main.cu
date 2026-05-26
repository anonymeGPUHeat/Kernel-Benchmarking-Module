#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "update_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
uint32_t hash_value_index_count_num = 1;
int embedding_vec_size = XSIZE*YSIZE;
const size_t *deltaw_hash_value_index = NULL;
cudaMalloc(&deltaw_hash_value_index, XSIZE*YSIZE*sizeof(const size_t));
const float *deltaw = NULL;
cudaMalloc(&deltaw, XSIZE*YSIZE*sizeof(const float));
float *hash_table_value = NULL;
cudaMalloc(&hash_table_value, XSIZE*YSIZE*sizeof(float));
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
update_kernel<<<gridBlock,threadBlock>>>(hash_value_index_count_num,embedding_vec_size,deltaw_hash_value_index,deltaw,hash_table_value);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
update_kernel<<<gridBlock,threadBlock>>>(hash_value_index_count_num,embedding_vec_size,deltaw_hash_value_index,deltaw,hash_table_value);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
update_kernel<<<gridBlock,threadBlock>>>(hash_value_index_count_num,embedding_vec_size,deltaw_hash_value_index,deltaw,hash_table_value);
cudaDeviceSynchronize();
}
cudaFree(deltaw_hash_value_index);
cudaFree(deltaw);
cudaFree(hash_table_value);
}