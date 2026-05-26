#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "k_reorder_send_buf_total.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int nr_prts = 1;
int nr_total_blocks = 1;
uint *d_bidx = NULL;
cudaMalloc(&d_bidx, XSIZE*YSIZE*sizeof(uint));
uint *d_sums = NULL;
cudaMalloc(&d_sums, XSIZE*YSIZE*sizeof(uint));
float4 *d_xi4 = NULL;
cudaMalloc(&d_xi4, XSIZE*YSIZE*sizeof(float4));
float4 *d_pxi4 = NULL;
cudaMalloc(&d_pxi4, XSIZE*YSIZE*sizeof(float4));
float4 *d_xchg_xi4 = NULL;
cudaMalloc(&d_xchg_xi4, XSIZE*YSIZE*sizeof(float4));
float4 *d_xchg_pxi4 = NULL;
cudaMalloc(&d_xchg_pxi4, XSIZE*YSIZE*sizeof(float4));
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
k_reorder_send_buf_total<<<gridBlock,threadBlock>>>(nr_prts,nr_total_blocks,d_bidx,d_sums,d_xi4,d_pxi4,d_xchg_xi4,d_xchg_pxi4);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
k_reorder_send_buf_total<<<gridBlock,threadBlock>>>(nr_prts,nr_total_blocks,d_bidx,d_sums,d_xi4,d_pxi4,d_xchg_xi4,d_xchg_pxi4);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
k_reorder_send_buf_total<<<gridBlock,threadBlock>>>(nr_prts,nr_total_blocks,d_bidx,d_sums,d_xi4,d_pxi4,d_xchg_xi4,d_xchg_pxi4);
cudaDeviceSynchronize();
}
cudaFree(d_bidx);
cudaFree(d_sums);
cudaFree(d_xi4);
cudaFree(d_pxi4);
cudaFree(d_xchg_xi4);
cudaFree(d_xchg_pxi4);
}