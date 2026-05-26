#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "get_iou_cuda_.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int nInstance = 1;
int nProposal = 1;
int *proposals_idx = NULL;
cudaMalloc(&proposals_idx, XSIZE*YSIZE*sizeof(int));
int *proposals_offset = NULL;
cudaMalloc(&proposals_offset, XSIZE*YSIZE*sizeof(int));
long *instance_labels = NULL;
cudaMalloc(&instance_labels, XSIZE*YSIZE*sizeof(long));
int *instance_pointnum = NULL;
cudaMalloc(&instance_pointnum, XSIZE*YSIZE*sizeof(int));
float *proposals_iou = NULL;
cudaMalloc(&proposals_iou, XSIZE*YSIZE*sizeof(float));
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
get_iou_cuda_<<<gridBlock,threadBlock>>>(nInstance,nProposal,proposals_idx,proposals_offset,instance_labels,instance_pointnum,proposals_iou);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
get_iou_cuda_<<<gridBlock,threadBlock>>>(nInstance,nProposal,proposals_idx,proposals_offset,instance_labels,instance_pointnum,proposals_iou);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
get_iou_cuda_<<<gridBlock,threadBlock>>>(nInstance,nProposal,proposals_idx,proposals_offset,instance_labels,instance_pointnum,proposals_iou);
cudaDeviceSynchronize();
}
cudaFree(proposals_idx);
cudaFree(proposals_offset);
cudaFree(instance_labels);
cudaFree(instance_pointnum);
cudaFree(proposals_iou);
}