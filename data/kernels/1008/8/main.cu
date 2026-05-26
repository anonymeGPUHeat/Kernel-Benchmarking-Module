#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "CorrelateData.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int nthreads = 1;
int num = 1;
int topwidth = XSIZE;
int topheight = YSIZE;
int topchannels = 1;
int topcount = 1;
int max_displacement = 1;
int neighborhood_grid_radius = 1;
int neighborhood_grid_width = XSIZE;
int kernel_radius = 1;
int kernel_size = XSIZE*YSIZE;
int stride1 = 2;
int stride2 = 2;
int bottomwidth = XSIZE;
int bottomheight = YSIZE;
int bottomchannels = 1;
const float *bottom0 = NULL;
cudaMalloc(&bottom0, XSIZE*YSIZE*sizeof(const float));
const float *bottom1 = NULL;
cudaMalloc(&bottom1, XSIZE*YSIZE*sizeof(const float));
float *top = NULL;
cudaMalloc(&top, XSIZE*YSIZE*sizeof(float));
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
CorrelateData<<<gridBlock,threadBlock>>>(nthreads,num,topwidth,topheight,topchannels,topcount,max_displacement,neighborhood_grid_radius,neighborhood_grid_width,kernel_radius,kernel_size,stride1,stride2,bottomwidth,bottomheight,bottomchannels,bottom0,bottom1,top);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
CorrelateData<<<gridBlock,threadBlock>>>(nthreads,num,topwidth,topheight,topchannels,topcount,max_displacement,neighborhood_grid_radius,neighborhood_grid_width,kernel_radius,kernel_size,stride1,stride2,bottomwidth,bottomheight,bottomchannels,bottom0,bottom1,top);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
CorrelateData<<<gridBlock,threadBlock>>>(nthreads,num,topwidth,topheight,topchannels,topcount,max_displacement,neighborhood_grid_radius,neighborhood_grid_width,kernel_radius,kernel_size,stride1,stride2,bottomwidth,bottomheight,bottomchannels,bottom0,bottom1,top);
cudaDeviceSynchronize();
}
cudaFree(bottom0);
cudaFree(bottom1);
cudaFree(top);
}