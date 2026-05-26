#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "force_calc_EMA.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *Force = NULL;
cudaMalloc(&Force, XSIZE*YSIZE*sizeof(float));
double *Force_old = NULL;
cudaMalloc(&Force_old, XSIZE*YSIZE*sizeof(double));
int num_atom = 1;
int num_q = 1;
float *f_ptxc = NULL;
cudaMalloc(&f_ptxc, XSIZE*YSIZE*sizeof(float));
float *f_ptyc = NULL;
cudaMalloc(&f_ptyc, XSIZE*YSIZE*sizeof(float));
float *f_ptzc = NULL;
cudaMalloc(&f_ptzc, XSIZE*YSIZE*sizeof(float));
int num_atom2 = 1;
int num_q2 = 1;
int *Ele = NULL;
cudaMalloc(&Ele, XSIZE*YSIZE*sizeof(int));
double EMA_norm = 1;
float force_ramp = XSIZE*YSIZE;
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
force_calc_EMA<<<gridBlock,threadBlock>>>(Force,Force_old,num_atom,num_q,f_ptxc,f_ptyc,f_ptzc,num_atom2,num_q2,Ele,EMA_norm,force_ramp);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
force_calc_EMA<<<gridBlock,threadBlock>>>(Force,Force_old,num_atom,num_q,f_ptxc,f_ptyc,f_ptzc,num_atom2,num_q2,Ele,EMA_norm,force_ramp);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
force_calc_EMA<<<gridBlock,threadBlock>>>(Force,Force_old,num_atom,num_q,f_ptxc,f_ptyc,f_ptzc,num_atom2,num_q2,Ele,EMA_norm,force_ramp);
cudaDeviceSynchronize();
}
cudaFree(Force);
cudaFree(Force_old);
cudaFree(f_ptxc);
cudaFree(f_ptyc);
cudaFree(f_ptzc);
cudaFree(Ele);
}