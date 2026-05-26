#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "scatter_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *x_coors = NULL;
cudaMalloc(&x_coors, XSIZE*YSIZE*sizeof(int));
int *y_coors = NULL;
cudaMalloc(&y_coors, XSIZE*YSIZE*sizeof(int));
float *pfe_output = NULL;
cudaMalloc(&pfe_output, XSIZE*YSIZE*sizeof(float));
float *scattered_feature = NULL;
cudaMalloc(&scattered_feature, XSIZE*YSIZE*sizeof(float));
const int max_num_pillars_ = 1;
const int grid_x_size = 1;
const int grid_y_size = 1;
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
scatter_kernel<<<gridBlock,threadBlock>>>(x_coors,y_coors,pfe_output,scattered_feature,max_num_pillars_,grid_x_size,grid_y_size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
scatter_kernel<<<gridBlock,threadBlock>>>(x_coors,y_coors,pfe_output,scattered_feature,max_num_pillars_,grid_x_size,grid_y_size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
scatter_kernel<<<gridBlock,threadBlock>>>(x_coors,y_coors,pfe_output,scattered_feature,max_num_pillars_,grid_x_size,grid_y_size);
cudaDeviceSynchronize();
}
cudaFree(x_coors);
cudaFree(y_coors);
cudaFree(pfe_output);
cudaFree(scattered_feature);
}