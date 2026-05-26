#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kEltwiseL2SVMCost.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *ydata = NULL;
cudaMalloc(&ydata, XSIZE*YSIZE*sizeof(float));
float *ldata = NULL;
cudaMalloc(&ldata, XSIZE*YSIZE*sizeof(float));
float *pre_grad = NULL;
cudaMalloc(&pre_grad, XSIZE*YSIZE*sizeof(float));
float *all_cost = NULL;
cudaMalloc(&all_cost, XSIZE*YSIZE*sizeof(float));
float a = 2;
float b = 2;
int numCases = 1;
int numTasks = 1;
int per_thread_case = 1;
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
kEltwiseL2SVMCost<<<gridBlock,threadBlock>>>(ydata,ldata,pre_grad,all_cost,a,b,numCases,numTasks,per_thread_case);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kEltwiseL2SVMCost<<<gridBlock,threadBlock>>>(ydata,ldata,pre_grad,all_cost,a,b,numCases,numTasks,per_thread_case);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kEltwiseL2SVMCost<<<gridBlock,threadBlock>>>(ydata,ldata,pre_grad,all_cost,a,b,numCases,numTasks,per_thread_case);
cudaDeviceSynchronize();
}
cudaFree(ydata);
cudaFree(ldata);
cudaFree(pre_grad);
cudaFree(all_cost);
}