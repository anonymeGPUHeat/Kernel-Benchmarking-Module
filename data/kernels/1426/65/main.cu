#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "make_pillar_histo_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float *dev_points = NULL;
cudaMalloc(&dev_points, XSIZE*YSIZE*sizeof(const float));
float *dev_pillar_x_in_coors = NULL;
cudaMalloc(&dev_pillar_x_in_coors, XSIZE*YSIZE*sizeof(float));
float *dev_pillar_y_in_coors = NULL;
cudaMalloc(&dev_pillar_y_in_coors, XSIZE*YSIZE*sizeof(float));
float *dev_pillar_z_in_coors = NULL;
cudaMalloc(&dev_pillar_z_in_coors, XSIZE*YSIZE*sizeof(float));
float *dev_pillar_i_in_coors = NULL;
cudaMalloc(&dev_pillar_i_in_coors, XSIZE*YSIZE*sizeof(float));
int *pillar_count_histo = NULL;
cudaMalloc(&pillar_count_histo, XSIZE*YSIZE*sizeof(int));
const int num_points = 1;
const int max_points_per_pillar = 1;
const int GRID_X_SIZE = 1;
const int GRID_Y_SIZE = 1;
const int GRID_Z_SIZE = 1;
const float MIN_X_RANGE = 1;
const float MIN_Y_RANGE = 1;
const float MIN_Z_RANGE = 1;
const float PILLAR_X_SIZE = 1;
const float PILLAR_Y_SIZE = 1;
const float PILLAR_Z_SIZE = 1;
const int NUM_BOX_CORNERS = 1;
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
make_pillar_histo_kernel<<<gridBlock,threadBlock>>>(dev_points,dev_pillar_x_in_coors,dev_pillar_y_in_coors,dev_pillar_z_in_coors,dev_pillar_i_in_coors,pillar_count_histo,num_points,max_points_per_pillar,GRID_X_SIZE,GRID_Y_SIZE,GRID_Z_SIZE,MIN_X_RANGE,MIN_Y_RANGE,MIN_Z_RANGE,PILLAR_X_SIZE,PILLAR_Y_SIZE,PILLAR_Z_SIZE,NUM_BOX_CORNERS);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
make_pillar_histo_kernel<<<gridBlock,threadBlock>>>(dev_points,dev_pillar_x_in_coors,dev_pillar_y_in_coors,dev_pillar_z_in_coors,dev_pillar_i_in_coors,pillar_count_histo,num_points,max_points_per_pillar,GRID_X_SIZE,GRID_Y_SIZE,GRID_Z_SIZE,MIN_X_RANGE,MIN_Y_RANGE,MIN_Z_RANGE,PILLAR_X_SIZE,PILLAR_Y_SIZE,PILLAR_Z_SIZE,NUM_BOX_CORNERS);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
make_pillar_histo_kernel<<<gridBlock,threadBlock>>>(dev_points,dev_pillar_x_in_coors,dev_pillar_y_in_coors,dev_pillar_z_in_coors,dev_pillar_i_in_coors,pillar_count_histo,num_points,max_points_per_pillar,GRID_X_SIZE,GRID_Y_SIZE,GRID_Z_SIZE,MIN_X_RANGE,MIN_Y_RANGE,MIN_Z_RANGE,PILLAR_X_SIZE,PILLAR_Y_SIZE,PILLAR_Z_SIZE,NUM_BOX_CORNERS);
cudaDeviceSynchronize();
}
cudaFree(dev_points);
cudaFree(dev_pillar_x_in_coors);
cudaFree(dev_pillar_y_in_coors);
cudaFree(dev_pillar_z_in_coors);
cudaFree(dev_pillar_i_in_coors);
cudaFree(pillar_count_histo);
}