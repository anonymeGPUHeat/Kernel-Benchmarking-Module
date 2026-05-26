#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "bilinearSamplingFromGrid.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *inputImages_data = NULL;
cudaMalloc(&inputImages_data, XSIZE*YSIZE*sizeof(float));
int inputImages_strideBatch = 2;
int inputImages_strideChannels = 2;
int inputImages_strideHeight = YSIZE;
int inputImages_strideWidth = XSIZE;
float *grids_data = NULL;
cudaMalloc(&grids_data, XSIZE*YSIZE*sizeof(float));
int grids_strideBatch = 2;
int grids_strideYX = 2;
int grids_strideHeight = YSIZE;
int grids_strideWidth = XSIZE;
float *output_data = NULL;
cudaMalloc(&output_data, XSIZE*YSIZE*sizeof(float));
int output_strideBatch = 2;
int output_strideChannels = 2;
int output_strideHeight = YSIZE;
int output_strideWidth = XSIZE;
int inputImages_channels = 1;
int inputImages_height = YSIZE;
int inputImages_width = XSIZE;
int output_width = XSIZE;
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
bilinearSamplingFromGrid<<<gridBlock,threadBlock>>>(inputImages_data,inputImages_strideBatch,inputImages_strideChannels,inputImages_strideHeight,inputImages_strideWidth,grids_data,grids_strideBatch,grids_strideYX,grids_strideHeight,grids_strideWidth,output_data,output_strideBatch,output_strideChannels,output_strideHeight,output_strideWidth,inputImages_channels,inputImages_height,inputImages_width,output_width);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
bilinearSamplingFromGrid<<<gridBlock,threadBlock>>>(inputImages_data,inputImages_strideBatch,inputImages_strideChannels,inputImages_strideHeight,inputImages_strideWidth,grids_data,grids_strideBatch,grids_strideYX,grids_strideHeight,grids_strideWidth,output_data,output_strideBatch,output_strideChannels,output_strideHeight,output_strideWidth,inputImages_channels,inputImages_height,inputImages_width,output_width);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
bilinearSamplingFromGrid<<<gridBlock,threadBlock>>>(inputImages_data,inputImages_strideBatch,inputImages_strideChannels,inputImages_strideHeight,inputImages_strideWidth,grids_data,grids_strideBatch,grids_strideYX,grids_strideHeight,grids_strideWidth,output_data,output_strideBatch,output_strideChannels,output_strideHeight,output_strideWidth,inputImages_channels,inputImages_height,inputImages_width,output_width);
cudaDeviceSynchronize();
}
cudaFree(inputImages_data);
cudaFree(grids_data);
cudaFree(output_data);
}