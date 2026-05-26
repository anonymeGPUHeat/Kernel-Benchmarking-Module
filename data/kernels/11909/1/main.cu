#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cudaTIGammaKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *extEV = NULL;
cudaMalloc(&extEV, XSIZE*YSIZE*sizeof(double));
double *x2 = NULL;
cudaMalloc(&x2, XSIZE*YSIZE*sizeof(double));
double *x3 = NULL;
cudaMalloc(&x3, XSIZE*YSIZE*sizeof(double));
unsigned char *tipX1 = NULL;
cudaMalloc(&tipX1, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *tipX2 = NULL;
cudaMalloc(&tipX2, XSIZE*YSIZE*sizeof(unsigned char));
double *r = NULL;
cudaMalloc(&r, XSIZE*YSIZE*sizeof(double));
double *uX1 = NULL;
cudaMalloc(&uX1, XSIZE*YSIZE*sizeof(double));
double *uX2 = NULL;
cudaMalloc(&uX2, XSIZE*YSIZE*sizeof(double));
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
cudaTIGammaKernel<<<gridBlock,threadBlock>>>(extEV,x2,x3,tipX1,tipX2,r,uX1,uX2);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cudaTIGammaKernel<<<gridBlock,threadBlock>>>(extEV,x2,x3,tipX1,tipX2,r,uX1,uX2);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cudaTIGammaKernel<<<gridBlock,threadBlock>>>(extEV,x2,x3,tipX1,tipX2,r,uX1,uX2);
cudaDeviceSynchronize();
}
cudaFree(extEV);
cudaFree(x2);
cudaFree(x3);
cudaFree(tipX1);
cudaFree(tipX2);
cudaFree(r);
cudaFree(uX1);
cudaFree(uX2);
}