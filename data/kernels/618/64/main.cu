#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_copy_NN_with_NN_assuption.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *d_temp_double_mem = NULL;
cudaMalloc(&d_temp_double_mem, XSIZE*YSIZE*sizeof(double));
int *d_nearest_neighbour_indexes = NULL;
cudaMalloc(&d_nearest_neighbour_indexes, XSIZE*YSIZE*sizeof(int));
int number_of_points = 1;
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
kernel_copy_NN_with_NN_assuption<<<gridBlock,threadBlock>>>(d_temp_double_mem,d_nearest_neighbour_indexes,number_of_points);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_copy_NN_with_NN_assuption<<<gridBlock,threadBlock>>>(d_temp_double_mem,d_nearest_neighbour_indexes,number_of_points);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_copy_NN_with_NN_assuption<<<gridBlock,threadBlock>>>(d_temp_double_mem,d_nearest_neighbour_indexes,number_of_points);
cudaDeviceSynchronize();
}
cudaFree(d_temp_double_mem);
cudaFree(d_nearest_neighbour_indexes);
}