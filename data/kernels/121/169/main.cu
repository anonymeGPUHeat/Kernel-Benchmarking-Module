#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kBoundingBoxLogisticGrad.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *mat = NULL;
cudaMalloc(&mat, XSIZE*YSIZE*sizeof(float));
int *bbox = NULL;
cudaMalloc(&bbox, XSIZE*YSIZE*sizeof(int));
int *label = NULL;
cudaMalloc(&label, XSIZE*YSIZE*sizeof(int));
int *seg = NULL;
cudaMalloc(&seg, XSIZE*YSIZE*sizeof(int));
float *indices = NULL;
cudaMalloc(&indices, XSIZE*YSIZE*sizeof(float));
float *width_offset = NULL;
cudaMalloc(&width_offset, XSIZE*YSIZE*sizeof(float));
float *height_offset = NULL;
cudaMalloc(&height_offset, XSIZE*YSIZE*sizeof(float));
int size = XSIZE*YSIZE;
int width = XSIZE;
int height = YSIZE;
int depth = 1;
float scale_width = XSIZE;
float scale_height = YSIZE;
float *grad = NULL;
cudaMalloc(&grad, XSIZE*YSIZE*sizeof(float));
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
kBoundingBoxLogisticGrad<<<gridBlock,threadBlock>>>(mat,bbox,label,seg,indices,width_offset,height_offset,size,width,height,depth,scale_width,scale_height,grad);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kBoundingBoxLogisticGrad<<<gridBlock,threadBlock>>>(mat,bbox,label,seg,indices,width_offset,height_offset,size,width,height,depth,scale_width,scale_height,grad);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kBoundingBoxLogisticGrad<<<gridBlock,threadBlock>>>(mat,bbox,label,seg,indices,width_offset,height_offset,size,width,height,depth,scale_width,scale_height,grad);
cudaDeviceSynchronize();
}
cudaFree(mat);
cudaFree(bbox);
cudaFree(label);
cudaFree(seg);
cudaFree(indices);
cudaFree(width_offset);
cudaFree(height_offset);
cudaFree(grad);
}