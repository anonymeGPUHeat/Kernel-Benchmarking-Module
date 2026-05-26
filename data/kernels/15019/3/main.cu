#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "block_normalization_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *histograms = NULL;
cudaMalloc(&histograms, XSIZE*YSIZE*sizeof(float));
float *descriptor = NULL;
cudaMalloc(&descriptor, XSIZE*YSIZE*sizeof(float));
int histograms_step = 1;
int block_grid_width = XSIZE;
int block_grid_height = YSIZE;
int block_width = XSIZE;
int block_height = YSIZE;
int num_bins = 1;
int cell_grid_width = XSIZE;
int block_stride_x = 2;
int block_stride_y = 2;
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
block_normalization_kernel<<<gridBlock,threadBlock>>>(histograms,descriptor,histograms_step,block_grid_width,block_grid_height,block_width,block_height,num_bins,cell_grid_width,block_stride_x,block_stride_y);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
block_normalization_kernel<<<gridBlock,threadBlock>>>(histograms,descriptor,histograms_step,block_grid_width,block_grid_height,block_width,block_height,num_bins,cell_grid_width,block_stride_x,block_stride_y);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
block_normalization_kernel<<<gridBlock,threadBlock>>>(histograms,descriptor,histograms_step,block_grid_width,block_grid_height,block_width,block_height,num_bins,cell_grid_width,block_stride_x,block_stride_y);
cudaDeviceSynchronize();
}
cudaFree(histograms);
cudaFree(descriptor);
}