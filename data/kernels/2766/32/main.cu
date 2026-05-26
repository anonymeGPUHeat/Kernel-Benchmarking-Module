#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cudaSGatherRP_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
unsigned int inputSizeX = 1;
unsigned int inputSizeY = 1;
unsigned int nbAnchors = 1;
unsigned int batchSize = 1;
const float *inputs = NULL;
cudaMalloc(&inputs, XSIZE*YSIZE*sizeof(const float));
const int *i = NULL;
cudaMalloc(&i, XSIZE*YSIZE*sizeof(const int));
const int *j = NULL;
cudaMalloc(&j, XSIZE*YSIZE*sizeof(const int));
const int *k = NULL;
cudaMalloc(&k, XSIZE*YSIZE*sizeof(const int));
const int *b = NULL;
cudaMalloc(&b, XSIZE*YSIZE*sizeof(const int));
const int *mask = NULL;
cudaMalloc(&mask, XSIZE*YSIZE*sizeof(const int));
float *outputs = NULL;
cudaMalloc(&outputs, XSIZE*YSIZE*sizeof(float));
int *anchors = NULL;
cudaMalloc(&anchors, XSIZE*YSIZE*sizeof(int));
unsigned int topN = 1;
const unsigned int nbProposals = 1;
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
cudaSGatherRP_kernel<<<gridBlock,threadBlock>>>(inputSizeX,inputSizeY,nbAnchors,batchSize,inputs,i,j,k,b,mask,outputs,anchors,topN,nbProposals);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cudaSGatherRP_kernel<<<gridBlock,threadBlock>>>(inputSizeX,inputSizeY,nbAnchors,batchSize,inputs,i,j,k,b,mask,outputs,anchors,topN,nbProposals);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cudaSGatherRP_kernel<<<gridBlock,threadBlock>>>(inputSizeX,inputSizeY,nbAnchors,batchSize,inputs,i,j,k,b,mask,outputs,anchors,topN,nbProposals);
cudaDeviceSynchronize();
}
cudaFree(inputs);
cudaFree(i);
cudaFree(j);
cudaFree(k);
cudaFree(b);
cudaFree(mask);
cudaFree(outputs);
cudaFree(anchors);
}