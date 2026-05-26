#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "read_G_matrix_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int S = 1;
int vertex_index = 1;
int *i_index = NULL;
cudaMalloc(&i_index, XSIZE*YSIZE*sizeof(int));
int *j_index = NULL;
cudaMalloc(&j_index, XSIZE*YSIZE*sizeof(int));
bool *is_Bennett = NULL;
cudaMalloc(&is_Bennett, XSIZE*YSIZE*sizeof(bool));
double *exp_Vj = NULL;
cudaMalloc(&exp_Vj, XSIZE*YSIZE*sizeof(double));
double *N_ptr = NULL;
cudaMalloc(&N_ptr, XSIZE*YSIZE*sizeof(double));
int LD_N = 1;
double *G_ptr = NULL;
cudaMalloc(&G_ptr, XSIZE*YSIZE*sizeof(double));
int LD_G = 1;
double *result_ptr = NULL;
cudaMalloc(&result_ptr, XSIZE*YSIZE*sizeof(double));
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
read_G_matrix_kernel<<<gridBlock,threadBlock>>>(S,vertex_index,i_index,j_index,is_Bennett,exp_Vj,N_ptr,LD_N,G_ptr,LD_G,result_ptr,incr);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
read_G_matrix_kernel<<<gridBlock,threadBlock>>>(S,vertex_index,i_index,j_index,is_Bennett,exp_Vj,N_ptr,LD_N,G_ptr,LD_G,result_ptr,incr);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
read_G_matrix_kernel<<<gridBlock,threadBlock>>>(S,vertex_index,i_index,j_index,is_Bennett,exp_Vj,N_ptr,LD_N,G_ptr,LD_G,result_ptr,incr);
cudaDeviceSynchronize();
}
cudaFree(i_index);
cudaFree(j_index);
cudaFree(is_Bennett);
cudaFree(exp_Vj);
cudaFree(N_ptr);
cudaFree(G_ptr);
cudaFree(result_ptr);
}