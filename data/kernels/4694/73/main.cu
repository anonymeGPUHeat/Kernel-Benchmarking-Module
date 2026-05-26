#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "compact2d_1D_array.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *input = NULL;
cudaMalloc(&input, XSIZE*YSIZE*sizeof(int));
int *output = NULL;
cudaMalloc(&output, XSIZE*YSIZE*sizeof(int));
int *output_column_index_array = NULL;
cudaMalloc(&output_column_index_array, XSIZE*YSIZE*sizeof(int));
int *output_row_index_array = NULL;
cudaMalloc(&output_row_index_array, XSIZE*YSIZE*sizeof(int));
int *prev_output_index_array = NULL;
cudaMalloc(&prev_output_index_array, XSIZE*YSIZE*sizeof(int));
int *auxiliry_array = NULL;
cudaMalloc(&auxiliry_array, XSIZE*YSIZE*sizeof(int));
int array_size = XSIZE*YSIZE;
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
compact2d_1D_array<<<gridBlock,threadBlock>>>(input,output,output_column_index_array,output_row_index_array,prev_output_index_array,auxiliry_array,array_size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
compact2d_1D_array<<<gridBlock,threadBlock>>>(input,output,output_column_index_array,output_row_index_array,prev_output_index_array,auxiliry_array,array_size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
compact2d_1D_array<<<gridBlock,threadBlock>>>(input,output,output_column_index_array,output_row_index_array,prev_output_index_array,auxiliry_array,array_size);
cudaDeviceSynchronize();
}
cudaFree(input);
cudaFree(output);
cudaFree(output_column_index_array);
cudaFree(output_row_index_array);
cudaFree(prev_output_index_array);
cudaFree(auxiliry_array);
}