#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "opt_cond_itr.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int num_train_cases = 1;
double *opt_cond = NULL;
cudaMalloc(&opt_cond, XSIZE*YSIZE*sizeof(double));
double alpha_high = 2;
double alpha_high_prev = 2;
int high_label = 1;
int high_indx = 1;
double alpha_low = 2;
double alpha_low_prev = 2;
int low_label = 1;
int low_indx = 1;
double *kernel_val_mat = NULL;
cudaMalloc(&kernel_val_mat, XSIZE*YSIZE*sizeof(double));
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
opt_cond_itr<<<gridBlock,threadBlock>>>(num_train_cases,opt_cond,alpha_high,alpha_high_prev,high_label,high_indx,alpha_low,alpha_low_prev,low_label,low_indx,kernel_val_mat);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
opt_cond_itr<<<gridBlock,threadBlock>>>(num_train_cases,opt_cond,alpha_high,alpha_high_prev,high_label,high_indx,alpha_low,alpha_low_prev,low_label,low_indx,kernel_val_mat);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
opt_cond_itr<<<gridBlock,threadBlock>>>(num_train_cases,opt_cond,alpha_high,alpha_high_prev,high_label,high_indx,alpha_low,alpha_low_prev,low_label,low_indx,kernel_val_mat);
cudaDeviceSynchronize();
}
cudaFree(opt_cond);
cudaFree(kernel_val_mat);
}