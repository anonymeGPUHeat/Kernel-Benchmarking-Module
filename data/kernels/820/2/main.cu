#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "prime_generator.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *d_input_list = NULL;
cudaMalloc(&d_input_list, XSIZE*YSIZE*sizeof(int));
uint64_cu *d_prime_list = NULL;
cudaMalloc(&d_prime_list, XSIZE*YSIZE*sizeof(uint64_cu));
uint64_cu *d_startPrimelist = NULL;
cudaMalloc(&d_startPrimelist, XSIZE*YSIZE*sizeof(uint64_cu));
uint64_cu *d_total_inputsize = NULL;
cudaMalloc(&d_total_inputsize, XSIZE*YSIZE*sizeof(uint64_cu));
uint64_cu *d_number_of_primes = NULL;
cudaMalloc(&d_number_of_primes, XSIZE*YSIZE*sizeof(uint64_cu));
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
prime_generator<<<gridBlock,threadBlock>>>(d_input_list,d_prime_list,d_startPrimelist,d_total_inputsize,d_number_of_primes);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
prime_generator<<<gridBlock,threadBlock>>>(d_input_list,d_prime_list,d_startPrimelist,d_total_inputsize,d_number_of_primes);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
prime_generator<<<gridBlock,threadBlock>>>(d_input_list,d_prime_list,d_startPrimelist,d_total_inputsize,d_number_of_primes);
cudaDeviceSynchronize();
}
cudaFree(d_input_list);
cudaFree(d_prime_list);
cudaFree(d_startPrimelist);
cudaFree(d_total_inputsize);
cudaFree(d_number_of_primes);
}