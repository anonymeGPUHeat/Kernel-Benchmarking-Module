#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "solvePDEKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *hPop = NULL;
cudaMalloc(&hPop, XSIZE*YSIZE*sizeof(float));
float *T_Last = NULL;
cudaMalloc(&T_Last, XSIZE*YSIZE*sizeof(float));
float *T_New = NULL;
cudaMalloc(&T_New, XSIZE*YSIZE*sizeof(float));
float *T_Surface = NULL;
cudaMalloc(&T_Surface, XSIZE*YSIZE*sizeof(float));
float Tw = 1;
float lamda = 1;
float pho = 1;
float ce = 1;
int ny = 1;
float dy = 1;
int nx = 1;
float dx = 1;
float tau = 1;
int tnpts = 1;
int tstep = 1;
float Vcast = 1;
int Section = 1;
float *ccml = NULL;
cudaMalloc(&ccml, XSIZE*YSIZE*sizeof(float));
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
solvePDEKernel<<<gridBlock,threadBlock>>>(hPop,T_Last,T_New,T_Surface,Tw,lamda,pho,ce,ny,dy,nx,dx,tau,tnpts,tstep,Vcast,Section,ccml);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
solvePDEKernel<<<gridBlock,threadBlock>>>(hPop,T_Last,T_New,T_Surface,Tw,lamda,pho,ce,ny,dy,nx,dx,tau,tnpts,tstep,Vcast,Section,ccml);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
solvePDEKernel<<<gridBlock,threadBlock>>>(hPop,T_Last,T_New,T_Surface,Tw,lamda,pho,ce,ny,dy,nx,dx,tau,tnpts,tstep,Vcast,Section,ccml);
cudaDeviceSynchronize();
}
cudaFree(hPop);
cudaFree(T_Last);
cudaFree(T_New);
cudaFree(T_Surface);
cudaFree(ccml);
}