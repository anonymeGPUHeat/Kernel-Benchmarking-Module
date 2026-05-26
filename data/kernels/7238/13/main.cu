#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_extract_roi.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *input = NULL;
cudaMalloc(&input, XSIZE*YSIZE*sizeof(float));
float *output = NULL;
cudaMalloc(&output, XSIZE*YSIZE*sizeof(float));
char *mean = NULL;
cudaMalloc(&mean, XSIZE*YSIZE*sizeof(char));
const int input_w = 1;
const int output_w = 1;
const int output_h = 1;
const int in_plane_r = 1;
const int in_plane_g = 1;
const int in_plane_b = 1;
const int out_plane_r = 1;
const int out_plane_g = 1;
const int out_plane_b = 1;
const int bbox_x = 1;
const int bbox_y = 1;
const int bbox_w = 1;
const int bbox_h = 1;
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
kernel_extract_roi<<<gridBlock,threadBlock>>>(input,output,mean,input_w,output_w,output_h,in_plane_r,in_plane_g,in_plane_b,out_plane_r,out_plane_g,out_plane_b,bbox_x,bbox_y,bbox_w,bbox_h);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_extract_roi<<<gridBlock,threadBlock>>>(input,output,mean,input_w,output_w,output_h,in_plane_r,in_plane_g,in_plane_b,out_plane_r,out_plane_g,out_plane_b,bbox_x,bbox_y,bbox_w,bbox_h);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_extract_roi<<<gridBlock,threadBlock>>>(input,output,mean,input_w,output_w,output_h,in_plane_r,in_plane_g,in_plane_b,out_plane_r,out_plane_g,out_plane_b,bbox_x,bbox_y,bbox_w,bbox_h);
cudaDeviceSynchronize();
}
cudaFree(input);
cudaFree(output);
cudaFree(mean);
}