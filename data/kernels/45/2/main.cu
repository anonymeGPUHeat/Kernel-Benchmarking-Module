#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "bfs_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
Node *d_graph_nodes = NULL;
cudaMalloc(&d_graph_nodes, XSIZE*YSIZE*sizeof(Node));
int *d_edge_list = NULL;
cudaMalloc(&d_edge_list, XSIZE*YSIZE*sizeof(int));
bool *d_graph_level = NULL;
cudaMalloc(&d_graph_level, XSIZE*YSIZE*sizeof(bool));
bool *d_graph_visited = NULL;
cudaMalloc(&d_graph_visited, XSIZE*YSIZE*sizeof(bool));
int *d_cost = NULL;
cudaMalloc(&d_cost, XSIZE*YSIZE*sizeof(int));
bool *loop = NULL;
cudaMalloc(&loop, XSIZE*YSIZE*sizeof(bool));
int no_of_nodes = 1;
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
bfs_kernel<<<gridBlock,threadBlock>>>(d_graph_nodes,d_edge_list,d_graph_level,d_graph_visited,d_cost,loop,no_of_nodes);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
bfs_kernel<<<gridBlock,threadBlock>>>(d_graph_nodes,d_edge_list,d_graph_level,d_graph_visited,d_cost,loop,no_of_nodes);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
bfs_kernel<<<gridBlock,threadBlock>>>(d_graph_nodes,d_edge_list,d_graph_level,d_graph_visited,d_cost,loop,no_of_nodes);
cudaDeviceSynchronize();
}
cudaFree(d_graph_nodes);
cudaFree(d_edge_list);
cudaFree(d_graph_level);
cudaFree(d_graph_visited);
cudaFree(d_cost);
cudaFree(loop);
}