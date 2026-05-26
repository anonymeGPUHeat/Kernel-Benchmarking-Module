#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "compute_row_on_Gamma_matrix_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int row_index = 1;
int vertex_index = 1;
int *indices = NULL;
cudaMalloc(&indices, XSIZE*YSIZE*sizeof(int));
double *exp_V = NULL;
cudaMalloc(&exp_V, XSIZE*YSIZE*sizeof(double));
double *N_ptr = NULL;
cudaMalloc(&N_ptr, XSIZE*YSIZE*sizeof(double));
int LD_N = 1;
double *G_ptr = NULL;
cudaMalloc(&G_ptr, XSIZE*YSIZE*sizeof(double));
int LD_G = 1;
double *row_ptr = NULL;
cudaMalloc(&row_ptr, XSIZE*YSIZE*sizeof(double));
int incr = 1;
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
compute_row_on_Gamma_matrix_kernel<<<gridBlock,threadBlock>>>(row_index,vertex_index,indices,exp_V,N_ptr,LD_N,G_ptr,LD_G,row_ptr,incr);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
compute_row_on_Gamma_matrix_kernel<<<gridBlock,threadBlock>>>(row_index,vertex_index,indices,exp_V,N_ptr,LD_N,G_ptr,LD_G,row_ptr,incr);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
compute_row_on_Gamma_matrix_kernel<<<gridBlock,threadBlock>>>(row_index,vertex_index,indices,exp_V,N_ptr,LD_N,G_ptr,LD_G,row_ptr,incr);
cudaDeviceSynchronize();
}
cudaFree(indices);
cudaFree(exp_V);
cudaFree(N_ptr);
cudaFree(G_ptr);
cudaFree(row_ptr);
}