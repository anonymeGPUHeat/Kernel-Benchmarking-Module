#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "scan_large_sum_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
unsigned int *output_block = NULL;
cudaMalloc(&output_block, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *output_val = NULL;
cudaMalloc(&output_val, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *output_pos = NULL;
cudaMalloc(&output_pos, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *input_val = NULL;
cudaMalloc(&input_val, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *input_pos = NULL;
cudaMalloc(&input_pos, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *histogram = NULL;
cudaMalloc(&histogram, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int pass = 1;
unsigned int block_num = 1;
unsigned int size = 1;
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
scan_large_sum_kernel<<<gridBlock,threadBlock>>>(output_block,output_val,output_pos,input_val,input_pos,histogram,pass,block_num,size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
scan_large_sum_kernel<<<gridBlock,threadBlock>>>(output_block,output_val,output_pos,input_val,input_pos,histogram,pass,block_num,size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
scan_large_sum_kernel<<<gridBlock,threadBlock>>>(output_block,output_val,output_pos,input_val,input_pos,histogram,pass,block_num,size);
cudaDeviceSynchronize();
}
cudaFree(output_block);
cudaFree(output_val);
cudaFree(output_pos);
cudaFree(input_val);
cudaFree(input_pos);
cudaFree(histogram);
}