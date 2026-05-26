#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "simKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int N_stgy = 1;
int N_batch = 2;
double *alpha = NULL;
cudaMalloc(&alpha, XSIZE*YSIZE*sizeof(double));
double *mid = NULL;
cudaMalloc(&mid, XSIZE*YSIZE*sizeof(double));
double *gap = NULL;
cudaMalloc(&gap, XSIZE*YSIZE*sizeof(double));
int *late = NULL;
cudaMalloc(&late, XSIZE*YSIZE*sizeof(int));
int *pos = NULL;
cudaMalloc(&pos, XSIZE*YSIZE*sizeof(int));
int *rest_lag = NULL;
cudaMalloc(&rest_lag, XSIZE*YSIZE*sizeof(int));
double *prof = NULL;
cudaMalloc(&prof, XSIZE*YSIZE*sizeof(double));
double *last_prc = NULL;
cudaMalloc(&last_prc, XSIZE*YSIZE*sizeof(double));
int *cnt = NULL;
cudaMalloc(&cnt, XSIZE*YSIZE*sizeof(int));
double fee = 1;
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
simKernel<<<gridBlock,threadBlock>>>(N_stgy,N_batch,alpha,mid,gap,late,pos,rest_lag,prof,last_prc,cnt,fee);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
simKernel<<<gridBlock,threadBlock>>>(N_stgy,N_batch,alpha,mid,gap,late,pos,rest_lag,prof,last_prc,cnt,fee);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
simKernel<<<gridBlock,threadBlock>>>(N_stgy,N_batch,alpha,mid,gap,late,pos,rest_lag,prof,last_prc,cnt,fee);
cudaDeviceSynchronize();
}
cudaFree(alpha);
cudaFree(mid);
cudaFree(gap);
cudaFree(late);
cudaFree(pos);
cudaFree(rest_lag);
cudaFree(prof);
cudaFree(last_prc);
cudaFree(cnt);
}