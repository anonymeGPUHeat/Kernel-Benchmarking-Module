#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_push_stochastic2.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *g_terminate = NULL;
cudaMalloc(&g_terminate, XSIZE*YSIZE*sizeof(int));
int *g_relabel_mask = NULL;
cudaMalloc(&g_relabel_mask, XSIZE*YSIZE*sizeof(int));
int *g_push_reser = NULL;
cudaMalloc(&g_push_reser, XSIZE*YSIZE*sizeof(int));
int *s_push_reser = NULL;
cudaMalloc(&s_push_reser, XSIZE*YSIZE*sizeof(int));
int *d_stochastic = NULL;
cudaMalloc(&d_stochastic, XSIZE*YSIZE*sizeof(int));
int *g_block_num = NULL;
cudaMalloc(&g_block_num, XSIZE*YSIZE*sizeof(int));
int width1 = XSIZE;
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
kernel_push_stochastic2<<<gridBlock,threadBlock>>>(g_terminate,g_relabel_mask,g_push_reser,s_push_reser,d_stochastic,g_block_num,width1);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_push_stochastic2<<<gridBlock,threadBlock>>>(g_terminate,g_relabel_mask,g_push_reser,s_push_reser,d_stochastic,g_block_num,width1);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_push_stochastic2<<<gridBlock,threadBlock>>>(g_terminate,g_relabel_mask,g_push_reser,s_push_reser,d_stochastic,g_block_num,width1);
cudaDeviceSynchronize();
}
cudaFree(g_terminate);
cudaFree(g_relabel_mask);
cudaFree(g_push_reser);
cudaFree(s_push_reser);
cudaFree(d_stochastic);
cudaFree(g_block_num);
}