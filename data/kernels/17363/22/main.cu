#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_bfs_t.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *g_push_reser = NULL;
cudaMalloc(&g_push_reser, XSIZE*YSIZE*sizeof(int));
int *g_sink_weight = NULL;
cudaMalloc(&g_sink_weight, XSIZE*YSIZE*sizeof(int));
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
kernel_bfs_t<<<gridBlock,threadBlock>>>(g_push_reser,g_sink_weight,g_graph_height,g_pixel_mask,vertex_num,width,height,vertex_num1,width1,height1);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_bfs_t<<<gridBlock,threadBlock>>>(g_push_reser,g_sink_weight,g_graph_height,g_pixel_mask,vertex_num,width,height,vertex_num1,width1,height1);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_bfs_t<<<gridBlock,threadBlock>>>(g_push_reser,g_sink_weight,g_graph_height,g_pixel_mask,vertex_num,width,height,vertex_num1,width1,height1);
cudaDeviceSynchronize();
}
cudaFree(g_push_reser);
cudaFree(g_sink_weight);
cudaFree(g_graph_height);
cudaFree(g_pixel_mask);
}