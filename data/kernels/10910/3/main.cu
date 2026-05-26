#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_test0_write.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
char *_ptr = NULL;
cudaMalloc(&_ptr, XSIZE*YSIZE*sizeof(char));
char *end_ptr = NULL;
cudaMalloc(&end_ptr, XSIZE*YSIZE*sizeof(char));
unsigned int pattern = 1;
unsigned int *err = NULL;
cudaMalloc(&err, XSIZE*YSIZE*sizeof(unsigned int));
unsigned long *err_addr = NULL;
cudaMalloc(&err_addr, XSIZE*YSIZE*sizeof(unsigned long));
unsigned long *err_expect = NULL;
cudaMalloc(&err_expect, XSIZE*YSIZE*sizeof(unsigned long));
unsigned long *err_current = NULL;
cudaMalloc(&err_current, XSIZE*YSIZE*sizeof(unsigned long));
unsigned long *err_second_read = NULL;
cudaMalloc(&err_second_read, XSIZE*YSIZE*sizeof(unsigned long));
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
kernel_test0_write<<<gridBlock,threadBlock>>>(_ptr,end_ptr,pattern,err,err_addr,err_expect,err_current,err_second_read);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_test0_write<<<gridBlock,threadBlock>>>(_ptr,end_ptr,pattern,err,err_addr,err_expect,err_current,err_second_read);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_test0_write<<<gridBlock,threadBlock>>>(_ptr,end_ptr,pattern,err,err_addr,err_expect,err_current,err_second_read);
cudaDeviceSynchronize();
}
cudaFree(_ptr);
cudaFree(end_ptr);
cudaFree(err);
cudaFree(err_addr);
cudaFree(err_expect);
cudaFree(err_current);
cudaFree(err_second_read);
}