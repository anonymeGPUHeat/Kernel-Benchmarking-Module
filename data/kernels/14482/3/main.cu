#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_div.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
char *newB = NULL;
cudaMalloc(&newB, XSIZE*YSIZE*sizeof(char));
char *first = NULL;
cudaMalloc(&first, XSIZE*YSIZE*sizeof(char));
char *second = NULL;
cudaMalloc(&second, XSIZE*YSIZE*sizeof(char));
int size_first = XSIZE*YSIZE;
int size_second = XSIZE*YSIZE;
int *size_newB = NULL;
cudaMalloc(&size_newB, XSIZE*YSIZE*sizeof(int));
char *aux = NULL;
cudaMalloc(&aux, XSIZE*YSIZE*sizeof(char));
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
kernel_div<<<gridBlock,threadBlock>>>(newB,first,second,size_first,size_second,size_newB,aux);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_div<<<gridBlock,threadBlock>>>(newB,first,second,size_first,size_second,size_newB,aux);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_div<<<gridBlock,threadBlock>>>(newB,first,second,size_first,size_second,size_newB,aux);
cudaDeviceSynchronize();
}
cudaFree(newB);
cudaFree(first);
cudaFree(second);
cudaFree(size_newB);
cudaFree(aux);
}