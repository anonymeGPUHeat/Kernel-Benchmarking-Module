#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "sum_S_calc.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *S_calcc = NULL;
cudaMalloc(&S_calcc, XSIZE*YSIZE*sizeof(float));
float *f_ptxc = NULL;
cudaMalloc(&f_ptxc, XSIZE*YSIZE*sizeof(float));
float *f_ptyc = NULL;
cudaMalloc(&f_ptyc, XSIZE*YSIZE*sizeof(float));
float *f_ptzc = NULL;
cudaMalloc(&f_ptzc, XSIZE*YSIZE*sizeof(float));
float *S_calc = NULL;
cudaMalloc(&S_calc, XSIZE*YSIZE*sizeof(float));
float *Aq = NULL;
cudaMalloc(&Aq, XSIZE*YSIZE*sizeof(float));
float *q_S_ref_dS = NULL;
cudaMalloc(&q_S_ref_dS, XSIZE*YSIZE*sizeof(float));
int num_q = 1;
int num_atom = 1;
int num_atom2 = 1;
float alpha = 2;
float k_chi = 1;
float *sigma2 = NULL;
cudaMalloc(&sigma2, XSIZE*YSIZE*sizeof(float));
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
sum_S_calc<<<gridBlock,threadBlock>>>(S_calcc,f_ptxc,f_ptyc,f_ptzc,S_calc,Aq,q_S_ref_dS,num_q,num_atom,num_atom2,alpha,k_chi,sigma2);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
sum_S_calc<<<gridBlock,threadBlock>>>(S_calcc,f_ptxc,f_ptyc,f_ptzc,S_calc,Aq,q_S_ref_dS,num_q,num_atom,num_atom2,alpha,k_chi,sigma2);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
sum_S_calc<<<gridBlock,threadBlock>>>(S_calcc,f_ptxc,f_ptyc,f_ptzc,S_calc,Aq,q_S_ref_dS,num_q,num_atom,num_atom2,alpha,k_chi,sigma2);
cudaDeviceSynchronize();
}
cudaFree(S_calcc);
cudaFree(f_ptxc);
cudaFree(f_ptyc);
cudaFree(f_ptzc);
cudaFree(S_calc);
cudaFree(Aq);
cudaFree(q_S_ref_dS);
cudaFree(sigma2);
}