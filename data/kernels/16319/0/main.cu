#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "normalize_energy_gpu.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *ksn2e = NULL;
cudaMalloc(&ksn2e, XSIZE*YSIZE*sizeof(float));
float *ksn2f = NULL;
cudaMalloc(&ksn2f, XSIZE*YSIZE*sizeof(float));
double omega_re = 1;
double omega_im = 1;
float *nm2v_re = NULL;
cudaMalloc(&nm2v_re, XSIZE*YSIZE*sizeof(float));
float *nm2v_im = NULL;
cudaMalloc(&nm2v_im, XSIZE*YSIZE*sizeof(float));
int nfermi = 1;
int norbs = 1;
int nvirt = 1;
int vstart = 1;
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
normalize_energy_gpu<<<gridBlock,threadBlock>>>(ksn2e,ksn2f,omega_re,omega_im,nm2v_re,nm2v_im,nfermi,norbs,nvirt,vstart);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
normalize_energy_gpu<<<gridBlock,threadBlock>>>(ksn2e,ksn2f,omega_re,omega_im,nm2v_re,nm2v_im,nfermi,norbs,nvirt,vstart);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
normalize_energy_gpu<<<gridBlock,threadBlock>>>(ksn2e,ksn2f,omega_re,omega_im,nm2v_re,nm2v_im,nfermi,norbs,nvirt,vstart);
cudaDeviceSynchronize();
}
cudaFree(ksn2e);
cudaFree(ksn2f);
cudaFree(nm2v_re);
cudaFree(nm2v_im);
}