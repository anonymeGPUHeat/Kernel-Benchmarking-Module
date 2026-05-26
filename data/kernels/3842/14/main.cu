#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "columnarize_groups.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int8_t *columnar_buffer = NULL;
cudaMalloc(&columnar_buffer, XSIZE*YSIZE*sizeof(int8_t));
const int8_t *rowwise_buffer = NULL;
cudaMalloc(&rowwise_buffer, XSIZE*YSIZE*sizeof(const int8_t));
const size_t row_count = XSIZE*YSIZE;
const size_t col_count = XSIZE*YSIZE;
const size_t *col_widths = NULL;
cudaMalloc(&col_widths, XSIZE*YSIZE*sizeof(const size_t));
const size_t row_size = XSIZE*YSIZE;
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
columnarize_groups<<<gridBlock,threadBlock>>>(columnar_buffer,rowwise_buffer,row_count,col_count,col_widths,row_size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
columnarize_groups<<<gridBlock,threadBlock>>>(columnar_buffer,rowwise_buffer,row_count,col_count,col_widths,row_size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
columnarize_groups<<<gridBlock,threadBlock>>>(columnar_buffer,rowwise_buffer,row_count,col_count,col_widths,row_size);
cudaDeviceSynchronize();
}
cudaFree(columnar_buffer);
cudaFree(rowwise_buffer);
cudaFree(col_widths);
}