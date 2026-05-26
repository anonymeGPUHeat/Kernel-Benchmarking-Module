#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "create_FF_full_FoXS_surf_grad.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *FF_table = NULL;
cudaMalloc(&FF_table, XSIZE*YSIZE*sizeof(float));
float *V = NULL;
cudaMalloc(&V, XSIZE*YSIZE*sizeof(float));
float c2 = 1;
int *Ele = NULL;
cudaMalloc(&Ele, XSIZE*YSIZE*sizeof(int));
float *FF_full = NULL;
cudaMalloc(&FF_full, XSIZE*YSIZE*sizeof(float));
float *surf_grad = NULL;
cudaMalloc(&surf_grad, XSIZE*YSIZE*sizeof(float));
int num_q = 1;
int num_ele = 1;
int num_atom = 1;
int num_atom2 = 1;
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
create_FF_full_FoXS_surf_grad<<<gridBlock,threadBlock>>>(FF_table,V,c2,Ele,FF_full,surf_grad,num_q,num_ele,num_atom,num_atom2);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
create_FF_full_FoXS_surf_grad<<<gridBlock,threadBlock>>>(FF_table,V,c2,Ele,FF_full,surf_grad,num_q,num_ele,num_atom,num_atom2);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
create_FF_full_FoXS_surf_grad<<<gridBlock,threadBlock>>>(FF_table,V,c2,Ele,FF_full,surf_grad,num_q,num_ele,num_atom,num_atom2);
cudaDeviceSynchronize();
}
cudaFree(FF_table);
cudaFree(V);
cudaFree(Ele);
cudaFree(FF_full);
cudaFree(surf_grad);
}