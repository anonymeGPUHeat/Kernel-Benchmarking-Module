#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "DeformablePSROIPoolForwardKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int count = 1;
const double *bottom_data = NULL;
cudaMalloc(&bottom_data, XSIZE*YSIZE*sizeof(const double));
const double spatial_scale = 1;
const int channels = 1;
const int height = 1;
const int width = 1;
const int pooled_height = 1;
const int pooled_width = 1;
const double *bottom_rois = NULL;
cudaMalloc(&bottom_rois, XSIZE*YSIZE*sizeof(const double));
const double *bottom_trans = NULL;
cudaMalloc(&bottom_trans, XSIZE*YSIZE*sizeof(const double));
const int no_trans = 1;
const double trans_std = 1;
const int sample_per_part = 1;
const int output_dim = 1;
const int group_size = 1;
const int part_size = 1;
const int num_classes = 1;
const int channels_each_class = 1;
double *top_data = NULL;
cudaMalloc(&top_data, XSIZE*YSIZE*sizeof(double));
double *top_count = NULL;
cudaMalloc(&top_count, XSIZE*YSIZE*sizeof(double));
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
DeformablePSROIPoolForwardKernel<<<gridBlock,threadBlock>>>(count,bottom_data,spatial_scale,channels,height,width,pooled_height,pooled_width,bottom_rois,bottom_trans,no_trans,trans_std,sample_per_part,output_dim,group_size,part_size,num_classes,channels_each_class,top_data,top_count);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
DeformablePSROIPoolForwardKernel<<<gridBlock,threadBlock>>>(count,bottom_data,spatial_scale,channels,height,width,pooled_height,pooled_width,bottom_rois,bottom_trans,no_trans,trans_std,sample_per_part,output_dim,group_size,part_size,num_classes,channels_each_class,top_data,top_count);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
DeformablePSROIPoolForwardKernel<<<gridBlock,threadBlock>>>(count,bottom_data,spatial_scale,channels,height,width,pooled_height,pooled_width,bottom_rois,bottom_trans,no_trans,trans_std,sample_per_part,output_dim,group_size,part_size,num_classes,channels_each_class,top_data,top_count);
cudaDeviceSynchronize();
}
cudaFree(bottom_data);
cudaFree(bottom_rois);
cudaFree(bottom_trans);
cudaFree(top_data);
cudaFree(top_count);
}