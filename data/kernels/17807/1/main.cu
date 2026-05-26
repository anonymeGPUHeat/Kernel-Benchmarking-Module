#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "device_BFS.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int *edges = NULL;
cudaMalloc(&edges, XSIZE*YSIZE*sizeof(const int));
const int *dests = NULL;
cudaMalloc(&dests, XSIZE*YSIZE*sizeof(const int));
int *labels = NULL;
cudaMalloc(&labels, XSIZE*YSIZE*sizeof(int));
int *visited = NULL;
cudaMalloc(&visited, XSIZE*YSIZE*sizeof(int));
int *c_frontier_tail = NULL;
cudaMalloc(&c_frontier_tail, XSIZE*YSIZE*sizeof(int));
int *c_frontier = NULL;
cudaMalloc(&c_frontier, XSIZE*YSIZE*sizeof(int));
int *p_frontier_tail = NULL;
cudaMalloc(&p_frontier_tail, XSIZE*YSIZE*sizeof(int));
int *p_frontier = NULL;
cudaMalloc(&p_frontier, XSIZE*YSIZE*sizeof(int));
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
device_BFS<<<gridBlock,threadBlock>>>(edges,dests,labels,visited,c_frontier_tail,c_frontier,p_frontier_tail,p_frontier);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
device_BFS<<<gridBlock,threadBlock>>>(edges,dests,labels,visited,c_frontier_tail,c_frontier,p_frontier_tail,p_frontier);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
device_BFS<<<gridBlock,threadBlock>>>(edges,dests,labels,visited,c_frontier_tail,c_frontier,p_frontier_tail,p_frontier);
cudaDeviceSynchronize();
}
cudaFree(edges);
cudaFree(dests);
cudaFree(labels);
cudaFree(visited);
cudaFree(c_frontier_tail);
cudaFree(c_frontier);
cudaFree(p_frontier_tail);
cudaFree(p_frontier);
}