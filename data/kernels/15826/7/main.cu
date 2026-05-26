#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "compute_Gamma_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *Gamma = NULL;
cudaMalloc(&Gamma, XSIZE*YSIZE*sizeof(double));
int Gamma_n = 1;
int Gamma_ld = 1;
double *N = NULL;
cudaMalloc(&N, XSIZE*YSIZE*sizeof(double));
int N_r = 1;
int N_c = 1;
int N_ld = 1;
double *G = NULL;
cudaMalloc(&G, XSIZE*YSIZE*sizeof(double));
int G_r = 1;
int G_c = 1;
int G_ld = 1;
int *random_vertex_vector = NULL;
cudaMalloc(&random_vertex_vector, XSIZE*YSIZE*sizeof(int));
double *exp_V = NULL;
cudaMalloc(&exp_V, XSIZE*YSIZE*sizeof(double));
double *exp_delta_V = NULL;
cudaMalloc(&exp_delta_V, XSIZE*YSIZE*sizeof(double));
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
compute_Gamma_kernel<<<gridBlock,threadBlock>>>(Gamma,Gamma_n,Gamma_ld,N,N_r,N_c,N_ld,G,G_r,G_c,G_ld,random_vertex_vector,exp_V,exp_delta_V);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
compute_Gamma_kernel<<<gridBlock,threadBlock>>>(Gamma,Gamma_n,Gamma_ld,N,N_r,N_c,N_ld,G,G_r,G_c,G_ld,random_vertex_vector,exp_V,exp_delta_V);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
compute_Gamma_kernel<<<gridBlock,threadBlock>>>(Gamma,Gamma_n,Gamma_ld,N,N_r,N_c,N_ld,G,G_r,G_c,G_ld,random_vertex_vector,exp_V,exp_delta_V);
cudaDeviceSynchronize();
}
cudaFree(Gamma);
cudaFree(N);
cudaFree(G);
cudaFree(random_vertex_vector);
cudaFree(exp_V);
cudaFree(exp_delta_V);
}