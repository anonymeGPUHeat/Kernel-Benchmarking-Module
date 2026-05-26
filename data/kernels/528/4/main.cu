#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "k3.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int N = 1;
int *augPath = NULL;
cudaMalloc(&augPath, XSIZE*YSIZE*sizeof(int));
bool *visited = NULL;
cudaMalloc(&visited, XSIZE*YSIZE*sizeof(bool));
int *frontier = NULL;
cudaMalloc(&frontier, XSIZE*YSIZE*sizeof(int));
bool *new_frontier = NULL;
cudaMalloc(&new_frontier, XSIZE*YSIZE*sizeof(bool));
bool *par_mat = NULL;
cudaMalloc(&par_mat, XSIZE*YSIZE*sizeof(bool));
int *cap_mat = NULL;
cudaMalloc(&cap_mat, XSIZE*YSIZE*sizeof(int));
bool *adj_mat = NULL;
cudaMalloc(&adj_mat, XSIZE*YSIZE*sizeof(bool));
int *cap_max_mat = NULL;
cudaMalloc(&cap_max_mat, XSIZE*YSIZE*sizeof(int));
int *maxflow = NULL;
cudaMalloc(&maxflow, XSIZE*YSIZE*sizeof(int));
bool *augFound = NULL;
cudaMalloc(&augFound, XSIZE*YSIZE*sizeof(bool));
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
k3<<<gridBlock,threadBlock>>>(N,augPath,visited,frontier,new_frontier,par_mat,cap_mat,adj_mat,cap_max_mat,maxflow,augFound);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
k3<<<gridBlock,threadBlock>>>(N,augPath,visited,frontier,new_frontier,par_mat,cap_mat,adj_mat,cap_max_mat,maxflow,augFound);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
k3<<<gridBlock,threadBlock>>>(N,augPath,visited,frontier,new_frontier,par_mat,cap_mat,adj_mat,cap_max_mat,maxflow,augFound);
cudaDeviceSynchronize();
}
cudaFree(augPath);
cudaFree(visited);
cudaFree(frontier);
cudaFree(new_frontier);
cudaFree(par_mat);
cudaFree(cap_mat);
cudaFree(adj_mat);
cudaFree(cap_max_mat);
cudaFree(maxflow);
cudaFree(augFound);
}