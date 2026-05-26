#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "g_updatePrimalVar.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *u = NULL;
cudaMalloc(&u, XSIZE*YSIZE*sizeof(float));
float *u_bar = NULL;
cudaMalloc(&u_bar, XSIZE*YSIZE*sizeof(float));
float *u_diff = NULL;
cudaMalloc(&u_diff, XSIZE*YSIZE*sizeof(float));
const float *p = NULL;
cudaMalloc(&p, XSIZE*YSIZE*sizeof(const float));
const float *f = NULL;
cudaMalloc(&f, XSIZE*YSIZE*sizeof(const float));
const float *scalar_op = NULL;
cudaMalloc(&scalar_op, XSIZE*YSIZE*sizeof(const float));
float tau = 1;
float theta = 1;
size_t width = XSIZE;
size_t height = YSIZE;
size_t channels = 1;
const bool *mask = NULL;
cudaMalloc(&mask, XSIZE*YSIZE*sizeof(const bool));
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
g_updatePrimalVar<<<gridBlock,threadBlock>>>(u,u_bar,u_diff,p,f,scalar_op,tau,theta,width,height,channels,mask);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
g_updatePrimalVar<<<gridBlock,threadBlock>>>(u,u_bar,u_diff,p,f,scalar_op,tau,theta,width,height,channels,mask);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
g_updatePrimalVar<<<gridBlock,threadBlock>>>(u,u_bar,u_diff,p,f,scalar_op,tau,theta,width,height,channels,mask);
cudaDeviceSynchronize();
}
cudaFree(u);
cudaFree(u_bar);
cudaFree(u_diff);
cudaFree(p);
cudaFree(f);
cudaFree(scalar_op);
cudaFree(mask);
}