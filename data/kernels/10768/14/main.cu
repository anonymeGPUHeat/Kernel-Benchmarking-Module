#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "prepareVerticalPottsProblems8ADMM.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *in = NULL;
cudaMalloc(&in, XSIZE*YSIZE*sizeof(float));
float *u = NULL;
cudaMalloc(&u, XSIZE*YSIZE*sizeof(float));
float *v = NULL;
cudaMalloc(&v, XSIZE*YSIZE*sizeof(float));
float *w_ = NULL;
cudaMalloc(&w_, XSIZE*YSIZE*sizeof(float));
float *z = NULL;
cudaMalloc(&z, XSIZE*YSIZE*sizeof(float));
float *weights = NULL;
cudaMalloc(&weights, XSIZE*YSIZE*sizeof(float));
float *weightsPrime = NULL;
cudaMalloc(&weightsPrime, XSIZE*YSIZE*sizeof(float));
float *lam1 = NULL;
cudaMalloc(&lam1, XSIZE*YSIZE*sizeof(float));
float *lam4 = NULL;
cudaMalloc(&lam4, XSIZE*YSIZE*sizeof(float));
float *lam5 = NULL;
cudaMalloc(&lam5, XSIZE*YSIZE*sizeof(float));
float mu = 1;
uint32_t w = XSIZE;
uint32_t h = YSIZE;
uint32_t nc = 1;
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
prepareVerticalPottsProblems8ADMM<<<gridBlock,threadBlock>>>(in,u,v,w_,z,weights,weightsPrime,lam1,lam4,lam5,mu,w,h,nc);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
prepareVerticalPottsProblems8ADMM<<<gridBlock,threadBlock>>>(in,u,v,w_,z,weights,weightsPrime,lam1,lam4,lam5,mu,w,h,nc);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
prepareVerticalPottsProblems8ADMM<<<gridBlock,threadBlock>>>(in,u,v,w_,z,weights,weightsPrime,lam1,lam4,lam5,mu,w,h,nc);
cudaDeviceSynchronize();
}
cudaFree(in);
cudaFree(u);
cudaFree(v);
cudaFree(w_);
cudaFree(z);
cudaFree(weights);
cudaFree(weightsPrime);
cudaFree(lam1);
cudaFree(lam4);
cudaFree(lam5);
}