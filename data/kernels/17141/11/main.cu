#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "ComplementNBLearnKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *feature_weights_ = NULL;
cudaMalloc(&feature_weights_, XSIZE*YSIZE*sizeof(float));
float *per_class_feature_sum_ = NULL;
cudaMalloc(&per_class_feature_sum_, XSIZE*YSIZE*sizeof(float));
float *per_feature_sum_ = NULL;
cudaMalloc(&per_feature_sum_, XSIZE*YSIZE*sizeof(float));
float *per_class_sum_ = NULL;
cudaMalloc(&per_class_sum_, XSIZE*YSIZE*sizeof(float));
float all_sum_ = 1;
unsigned int n_classes_ = 1;
unsigned int n_features_ = 1;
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
ComplementNBLearnKernel<<<gridBlock,threadBlock>>>(feature_weights_,per_class_feature_sum_,per_feature_sum_,per_class_sum_,all_sum_,n_classes_,n_features_);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
ComplementNBLearnKernel<<<gridBlock,threadBlock>>>(feature_weights_,per_class_feature_sum_,per_feature_sum_,per_class_sum_,all_sum_,n_classes_,n_features_);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
ComplementNBLearnKernel<<<gridBlock,threadBlock>>>(feature_weights_,per_class_feature_sum_,per_feature_sum_,per_class_sum_,all_sum_,n_classes_,n_features_);
cudaDeviceSynchronize();
}
cudaFree(feature_weights_);
cudaFree(per_class_feature_sum_);
cudaFree(per_feature_sum_);
cudaFree(per_class_sum_);
}