#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_bfs.cu"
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
int *g_graph_height = NULL;
cudaMalloc(&g_graph_height, XSIZE*YSIZE*sizeof(int));
bool *g_pixel_mask = NULL;
cudaMalloc(&g_pixel_mask, XSIZE*YSIZE*sizeof(bool));
int vertex_num = 1;
int width = XSIZE;
int height = YSIZE;
int vertex_num1 = 1;
int width1 = XSIZE;
int height1 = YSIZE;
bool *g_over = NULL;
cudaMalloc(&g_over, XSIZE*YSIZE*sizeof(bool));
int *g_counter = NULL;
cudaMalloc(&g_counter, XSIZE*YSIZE*sizeof(int));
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
kernel_bfs<<<gridBlock,threadBlock>>>(g_left_weight,g_right_weight,g_down_weight,g_up_weight,g_graph_height,g_pixel_mask,vertex_num,width,height,vertex_num1,width1,height1,g_over,g_counter);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_bfs<<<gridBlock,threadBlock>>>(g_left_weight,g_right_weight,g_down_weight,g_up_weight,g_graph_height,g_pixel_mask,vertex_num,width,height,vertex_num1,width1,height1,g_over,g_counter);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_bfs<<<gridBlock,threadBlock>>>(g_left_weight,g_right_weight,g_down_weight,g_up_weight,g_graph_height,g_pixel_mask,vertex_num,width,height,vertex_num1,width1,height1,g_over,g_counter);
cudaDeviceSynchronize();
}
cudaFree(g_left_weight);
cudaFree(g_right_weight);
cudaFree(g_down_weight);
cudaFree(g_up_weight);
cudaFree(g_graph_height);
cudaFree(g_pixel_mask);
cudaFree(g_over);
cudaFree(g_counter);
}