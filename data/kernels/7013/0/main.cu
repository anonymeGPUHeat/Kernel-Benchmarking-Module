#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "ray_shoot.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *maxX = NULL;
cudaMalloc(&maxX, XSIZE*YSIZE*sizeof(int));
int *maxY = NULL;
cudaMalloc(&maxY, XSIZE*YSIZE*sizeof(int));
float *lens_scale = NULL;
cudaMalloc(&lens_scale, XSIZE*YSIZE*sizeof(float));
float *xlens = NULL;
cudaMalloc(&xlens, XSIZE*YSIZE*sizeof(float));
float *ylens = NULL;
cudaMalloc(&ylens, XSIZE*YSIZE*sizeof(float));
float *eps = NULL;
cudaMalloc(&eps, XSIZE*YSIZE*sizeof(float));
int *num_lenses = NULL;
cudaMalloc(&num_lenses, XSIZE*YSIZE*sizeof(int));
float *dev_arr = NULL;
cudaMalloc(&dev_arr, XSIZE*YSIZE*sizeof(float));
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
ray_shoot<<<gridBlock,threadBlock>>>(maxX,maxY,lens_scale,xlens,ylens,eps,num_lenses,dev_arr);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
ray_shoot<<<gridBlock,threadBlock>>>(maxX,maxY,lens_scale,xlens,ylens,eps,num_lenses,dev_arr);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
ray_shoot<<<gridBlock,threadBlock>>>(maxX,maxY,lens_scale,xlens,ylens,eps,num_lenses,dev_arr);
cudaDeviceSynchronize();
}
cudaFree(maxX);
cudaFree(maxY);
cudaFree(lens_scale);
cudaFree(xlens);
cudaFree(ylens);
cudaFree(eps);
cudaFree(num_lenses);
cudaFree(dev_arr);
}