#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "findDesirabilityKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int size = XSIZE*YSIZE;
int optimalSize = XSIZE*YSIZE;
int *adjIndexes = NULL;
cudaMalloc(&adjIndexes, XSIZE*YSIZE*sizeof(int));
int *adjacency = NULL;
cudaMalloc(&adjacency, XSIZE*YSIZE*sizeof(int));
int *partition = NULL;
cudaMalloc(&partition, XSIZE*YSIZE*sizeof(int));
int *partSizes = NULL;
cudaMalloc(&partSizes, XSIZE*YSIZE*sizeof(int));
int *nodeWeights = NULL;
cudaMalloc(&nodeWeights, XSIZE*YSIZE*sizeof(int));
int *swap_to = NULL;
cudaMalloc(&swap_to, XSIZE*YSIZE*sizeof(int));
int *swap_from = NULL;
cudaMalloc(&swap_from, XSIZE*YSIZE*sizeof(int));
int *swap_index = NULL;
cudaMalloc(&swap_index, XSIZE*YSIZE*sizeof(int));
float *desirability = NULL;
cudaMalloc(&desirability, XSIZE*YSIZE*sizeof(float));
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
findDesirabilityKernel<<<gridBlock,threadBlock>>>(size,optimalSize,adjIndexes,adjacency,partition,partSizes,nodeWeights,swap_to,swap_from,swap_index,desirability);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
findDesirabilityKernel<<<gridBlock,threadBlock>>>(size,optimalSize,adjIndexes,adjacency,partition,partSizes,nodeWeights,swap_to,swap_from,swap_index,desirability);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
findDesirabilityKernel<<<gridBlock,threadBlock>>>(size,optimalSize,adjIndexes,adjacency,partition,partSizes,nodeWeights,swap_to,swap_from,swap_index,desirability);
cudaDeviceSynchronize();
}
cudaFree(adjIndexes);
cudaFree(adjacency);
cudaFree(partition);
cudaFree(partSizes);
cudaFree(nodeWeights);
cudaFree(swap_to);
cudaFree(swap_from);
cudaFree(swap_index);
cudaFree(desirability);
}