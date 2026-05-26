#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_push2_stochastic.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *g_left_weight = NULL;
cudaMalloc(&g_left_weight, XSIZE*YSIZE*sizeof(int));
int *g_right_weight = NULL;
cudaMalloc(&g_right_weight, XSIZE*YSIZE*sizeof(int));
int *g_down_weight = NULL;
cudaMalloc(&g_down_weight, XSIZE*YSIZE*sizeof(int));
int *g_up_weight = NULL;
cudaMalloc(&g_up_weight, XSIZE*YSIZE*sizeof(int));
int *g_sink_weight = NULL;
cudaMalloc(&g_sink_weight, XSIZE*YSIZE*sizeof(int));
int *g_push_reser = NULL;
cudaMalloc(&g_push_reser, XSIZE*YSIZE*sizeof(int));
int *g_pull_left = NULL;
cudaMalloc(&g_pull_left, XSIZE*YSIZE*sizeof(int));
int *g_pull_right = NULL;
cudaMalloc(&g_pull_right, XSIZE*YSIZE*sizeof(int));
int *g_pull_down = NULL;
cudaMalloc(&g_pull_down, XSIZE*YSIZE*sizeof(int));
int *g_pull_up = NULL;
cudaMalloc(&g_pull_up, XSIZE*YSIZE*sizeof(int));
int *g_relabel_mask = NULL;
cudaMalloc(&g_relabel_mask, XSIZE*YSIZE*sizeof(int));
int *g_graph_height = NULL;
cudaMalloc(&g_graph_height, XSIZE*YSIZE*sizeof(int));
int *g_height_write = NULL;
cudaMalloc(&g_height_write, XSIZE*YSIZE*sizeof(int));
int graph_size = XSIZE*YSIZE;
int width = XSIZE;
int rows = XSIZE;
int graph_size1 = XSIZE*YSIZE;
int width1 = XSIZE;
int rows1 = 1;
int *d_relabel = NULL;
cudaMalloc(&d_relabel, XSIZE*YSIZE*sizeof(int));
int *d_stochastic = NULL;
cudaMalloc(&d_stochastic, XSIZE*YSIZE*sizeof(int));
int *d_counter = NULL;
cudaMalloc(&d_counter, XSIZE*YSIZE*sizeof(int));
bool *d_finish = NULL;
cudaMalloc(&d_finish, XSIZE*YSIZE*sizeof(bool));
int *g_block_num = NULL;
cudaMalloc(&g_block_num, XSIZE*YSIZE*sizeof(int));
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
kernel_push2_stochastic<<<gridBlock,threadBlock>>>(g_left_weight,g_right_weight,g_down_weight,g_up_weight,g_sink_weight,g_push_reser,g_pull_left,g_pull_right,g_pull_down,g_pull_up,g_relabel_mask,g_graph_height,g_height_write,graph_size,width,rows,graph_size1,width1,rows1,d_relabel,d_stochastic,d_counter,d_finish,g_block_num);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_push2_stochastic<<<gridBlock,threadBlock>>>(g_left_weight,g_right_weight,g_down_weight,g_up_weight,g_sink_weight,g_push_reser,g_pull_left,g_pull_right,g_pull_down,g_pull_up,g_relabel_mask,g_graph_height,g_height_write,graph_size,width,rows,graph_size1,width1,rows1,d_relabel,d_stochastic,d_counter,d_finish,g_block_num);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_push2_stochastic<<<gridBlock,threadBlock>>>(g_left_weight,g_right_weight,g_down_weight,g_up_weight,g_sink_weight,g_push_reser,g_pull_left,g_pull_right,g_pull_down,g_pull_up,g_relabel_mask,g_graph_height,g_height_write,graph_size,width,rows,graph_size1,width1,rows1,d_relabel,d_stochastic,d_counter,d_finish,g_block_num);
cudaDeviceSynchronize();
}
cudaFree(g_left_weight);
cudaFree(g_right_weight);
cudaFree(g_down_weight);
cudaFree(g_up_weight);
cudaFree(g_sink_weight);
cudaFree(g_push_reser);
cudaFree(g_pull_left);
cudaFree(g_pull_right);
cudaFree(g_pull_down);
cudaFree(g_pull_up);
cudaFree(g_relabel_mask);
cudaFree(g_graph_height);
cudaFree(g_height_write);
cudaFree(d_relabel);
cudaFree(d_stochastic);
cudaFree(d_counter);
cudaFree(d_finish);
cudaFree(g_block_num);
}