#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "updateOutputWithTargetMV.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float *input = NULL;
cudaMalloc(&input, XSIZE*YSIZE*sizeof(const float));
const float *weight = NULL;
cudaMalloc(&weight, XSIZE*YSIZE*sizeof(const float));
const float *bias = NULL;
cudaMalloc(&bias, XSIZE*YSIZE*sizeof(const float));
const float *mapping = NULL;
cudaMalloc(&mapping, XSIZE*YSIZE*sizeof(const float));
const float *n_class_in_cluster = NULL;
cudaMalloc(&n_class_in_cluster, XSIZE*YSIZE*sizeof(const float));
const float *class_start_indices = NULL;
cudaMalloc(&class_start_indices, XSIZE*YSIZE*sizeof(const float));
const float *target = NULL;
cudaMalloc(&target, XSIZE*YSIZE*sizeof(const float));
const long input_stride0 = 1;
const long weight_stride0 = 1;
const long score_stride0 = 1;
long input_size = XSIZE*YSIZE;
float *score = NULL;
cudaMalloc(&score, XSIZE*YSIZE*sizeof(float));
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
updateOutputWithTargetMV<<<gridBlock,threadBlock>>>(input,weight,bias,mapping,n_class_in_cluster,class_start_indices,target,input_stride0,weight_stride0,score_stride0,input_size,score);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
updateOutputWithTargetMV<<<gridBlock,threadBlock>>>(input,weight,bias,mapping,n_class_in_cluster,class_start_indices,target,input_stride0,weight_stride0,score_stride0,input_size,score);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
updateOutputWithTargetMV<<<gridBlock,threadBlock>>>(input,weight,bias,mapping,n_class_in_cluster,class_start_indices,target,input_stride0,weight_stride0,score_stride0,input_size,score);
cudaDeviceSynchronize();
}
cudaFree(input);
cudaFree(weight);
cudaFree(bias);
cudaFree(mapping);
cudaFree(n_class_in_cluster);
cudaFree(class_start_indices);
cudaFree(target);
cudaFree(score);
}