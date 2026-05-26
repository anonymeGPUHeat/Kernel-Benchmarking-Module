#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "instance_iou_cuda_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int64_t total_gt_instances = 1;
const int64_t __restrict__ *nInstance = NULL;
cudaMalloc(&nInstance, XSIZE*YSIZE*sizeof(const int64_t __restrict__));
int nProposal = 1;
const int64_t __restrict__ *proposals_idx = NULL;
cudaMalloc(&proposals_idx, XSIZE*YSIZE*sizeof(const int64_t __restrict__));
const int64_t __restrict__ *proposals_offset = NULL;
cudaMalloc(&proposals_offset, XSIZE*YSIZE*sizeof(const int64_t __restrict__));
const int64_t __restrict__ *instance_labels = NULL;
cudaMalloc(&instance_labels, XSIZE*YSIZE*sizeof(const int64_t __restrict__));
const int64_t __restrict__ *offset_num_gt_instances = NULL;
cudaMalloc(&offset_num_gt_instances, XSIZE*YSIZE*sizeof(const int64_t __restrict__));
const int64_t __restrict__ *batch = NULL;
cudaMalloc(&batch, XSIZE*YSIZE*sizeof(const int64_t __restrict__));
const int64_t __restrict__ *instance_pointnum = NULL;
cudaMalloc(&instance_pointnum, XSIZE*YSIZE*sizeof(const int64_t __restrict__));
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
instance_iou_cuda_kernel<<<gridBlock,threadBlock>>>(total_gt_instances,nInstance,nProposal,proposals_idx,proposals_offset,instance_labels,offset_num_gt_instances,batch,instance_pointnum,proposals_iou);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
instance_iou_cuda_kernel<<<gridBlock,threadBlock>>>(total_gt_instances,nInstance,nProposal,proposals_idx,proposals_offset,instance_labels,offset_num_gt_instances,batch,instance_pointnum,proposals_iou);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
instance_iou_cuda_kernel<<<gridBlock,threadBlock>>>(total_gt_instances,nInstance,nProposal,proposals_idx,proposals_offset,instance_labels,offset_num_gt_instances,batch,instance_pointnum,proposals_iou);
cudaDeviceSynchronize();
}
cudaFree(nInstance);
cudaFree(proposals_idx);
cudaFree(proposals_offset);
cudaFree(instance_labels);
cudaFree(offset_num_gt_instances);
cudaFree(batch);
cudaFree(instance_pointnum);
cudaFree(proposals_iou);
}