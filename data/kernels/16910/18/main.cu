#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cleanup_spikes.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const double *Params = NULL;
cudaMalloc(&Params, XSIZE*YSIZE*sizeof(const double));
const float *data = NULL;
cudaMalloc(&data, XSIZE*YSIZE*sizeof(const float));
const float *mu = NULL;
cudaMalloc(&mu, XSIZE*YSIZE*sizeof(const float));
const float *err = NULL;
cudaMalloc(&err, XSIZE*YSIZE*sizeof(const float));
const float *eloss = NULL;
cudaMalloc(&eloss, XSIZE*YSIZE*sizeof(const float));
const int *ftype = NULL;
cudaMalloc(&ftype, XSIZE*YSIZE*sizeof(const int));
int *st = NULL;
cudaMalloc(&st, XSIZE*YSIZE*sizeof(int));
int *id = NULL;
cudaMalloc(&id, XSIZE*YSIZE*sizeof(int));
float *x = NULL;
cudaMalloc(&x, XSIZE*YSIZE*sizeof(float));
float *y = NULL;
cudaMalloc(&y, XSIZE*YSIZE*sizeof(float));
float *z = NULL;
cudaMalloc(&z, XSIZE*YSIZE*sizeof(float));
int *counter = NULL;
cudaMalloc(&counter, XSIZE*YSIZE*sizeof(int));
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
cleanup_spikes<<<gridBlock,threadBlock>>>(Params,data,mu,err,eloss,ftype,st,id,x,y,z,counter);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cleanup_spikes<<<gridBlock,threadBlock>>>(Params,data,mu,err,eloss,ftype,st,id,x,y,z,counter);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cleanup_spikes<<<gridBlock,threadBlock>>>(Params,data,mu,err,eloss,ftype,st,id,x,y,z,counter);
cudaDeviceSynchronize();
}
cudaFree(Params);
cudaFree(data);
cudaFree(mu);
cudaFree(err);
cudaFree(eloss);
cudaFree(ftype);
cudaFree(st);
cudaFree(id);
cudaFree(x);
cudaFree(y);
cudaFree(z);
cudaFree(counter);
}