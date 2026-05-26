#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "frontier_init_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *p_frontier_tail_d = NULL;
cudaMalloc(&p_frontier_tail_d, XSIZE*YSIZE*sizeof(int));
int *c_frontier_tail_d = NULL;
cudaMalloc(&c_frontier_tail_d, XSIZE*YSIZE*sizeof(int));
int *p_frontier_d = NULL;
cudaMalloc(&p_frontier_d, XSIZE*YSIZE*sizeof(int));
int *visited_d = NULL;
cudaMalloc(&visited_d, XSIZE*YSIZE*sizeof(int));
int *label_d = NULL;
cudaMalloc(&label_d, XSIZE*YSIZE*sizeof(int));
int source = 1;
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
frontier_init_kernel<<<gridBlock,threadBlock>>>(p_frontier_tail_d,c_frontier_tail_d,p_frontier_d,visited_d,label_d,source);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
frontier_init_kernel<<<gridBlock,threadBlock>>>(p_frontier_tail_d,c_frontier_tail_d,p_frontier_d,visited_d,label_d,source);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
frontier_init_kernel<<<gridBlock,threadBlock>>>(p_frontier_tail_d,c_frontier_tail_d,p_frontier_d,visited_d,label_d,source);
cudaDeviceSynchronize();
}
cudaFree(p_frontier_tail_d);
cudaFree(c_frontier_tail_d);
cudaFree(p_frontier_d);
cudaFree(visited_d);
cudaFree(label_d);
}