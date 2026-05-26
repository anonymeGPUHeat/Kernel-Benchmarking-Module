#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "box_encode_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *targets_dx = NULL;
cudaMalloc(&targets_dx, XSIZE*YSIZE*sizeof(float));
float *targets_dy = NULL;
cudaMalloc(&targets_dy, XSIZE*YSIZE*sizeof(float));
float *targets_dw = NULL;
cudaMalloc(&targets_dw, XSIZE*YSIZE*sizeof(float));
float *targets_dh = NULL;
cudaMalloc(&targets_dh, XSIZE*YSIZE*sizeof(float));
float4 *boxes = NULL;
cudaMalloc(&boxes, XSIZE*YSIZE*sizeof(float4));
float4 *anchors = NULL;
cudaMalloc(&anchors, XSIZE*YSIZE*sizeof(float4));
float wx = 1;
float wy = 1;
float ww = 1;
float wh = 1;
size_t gt = 1;
size_t idxJump = 1;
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
box_encode_kernel<<<gridBlock,threadBlock>>>(targets_dx,targets_dy,targets_dw,targets_dh,boxes,anchors,wx,wy,ww,wh,gt,idxJump);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
box_encode_kernel<<<gridBlock,threadBlock>>>(targets_dx,targets_dy,targets_dw,targets_dh,boxes,anchors,wx,wy,ww,wh,gt,idxJump);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
box_encode_kernel<<<gridBlock,threadBlock>>>(targets_dx,targets_dy,targets_dw,targets_dh,boxes,anchors,wx,wy,ww,wh,gt,idxJump);
cudaDeviceSynchronize();
}
cudaFree(targets_dx);
cudaFree(targets_dy);
cudaFree(targets_dw);
cudaFree(targets_dh);
cudaFree(boxes);
cudaFree(anchors);
}