#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "knapsackKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *profits = NULL;
cudaMalloc(&profits, XSIZE*YSIZE*sizeof(int));
int *weights = NULL;
cudaMalloc(&weights, XSIZE*YSIZE*sizeof(int));
int *input_f = NULL;
cudaMalloc(&input_f, XSIZE*YSIZE*sizeof(int));
int *output_f = NULL;
cudaMalloc(&output_f, XSIZE*YSIZE*sizeof(int));
int capacity = 1;
int c_min = 1;
int k = 1;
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
knapsackKernel<<<gridBlock,threadBlock>>>(profits,weights,input_f,output_f,capacity,c_min,k);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
knapsackKernel<<<gridBlock,threadBlock>>>(profits,weights,input_f,output_f,capacity,c_min,k);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
knapsackKernel<<<gridBlock,threadBlock>>>(profits,weights,input_f,output_f,capacity,c_min,k);
cudaDeviceSynchronize();
}
cudaFree(profits);
cudaFree(weights);
cudaFree(input_f);
cudaFree(output_f);
}