#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "calculate_A_ch_1_2.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *rho = NULL;
cudaMalloc(&rho, XSIZE*YSIZE*sizeof(float));
float *dz = NULL;
cudaMalloc(&dz, XSIZE*YSIZE*sizeof(float));
float *s_a = NULL;
cudaMalloc(&s_a, XSIZE*YSIZE*sizeof(float));
float *xx_or_yy = NULL;
cudaMalloc(&xx_or_yy, XSIZE*YSIZE*sizeof(float));
float *s_b = NULL;
cudaMalloc(&s_b, XSIZE*YSIZE*sizeof(float));
float K = 1;
int npix = 1;
int nchannels = 1;
int nimages = 1;
float *A_ch = NULL;
cudaMalloc(&A_ch, XSIZE*YSIZE*sizeof(float));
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
calculate_A_ch_1_2<<<gridBlock,threadBlock>>>(rho,dz,s_a,xx_or_yy,s_b,K,npix,nchannels,nimages,A_ch);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
calculate_A_ch_1_2<<<gridBlock,threadBlock>>>(rho,dz,s_a,xx_or_yy,s_b,K,npix,nchannels,nimages,A_ch);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
calculate_A_ch_1_2<<<gridBlock,threadBlock>>>(rho,dz,s_a,xx_or_yy,s_b,K,npix,nchannels,nimages,A_ch);
cudaDeviceSynchronize();
}
cudaFree(rho);
cudaFree(dz);
cudaFree(s_a);
cudaFree(xx_or_yy);
cudaFree(s_b);
cudaFree(A_ch);
}