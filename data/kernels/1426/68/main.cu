#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "make_extra_network_input_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *dev_x_coors_for_sub = NULL;
cudaMalloc(&dev_x_coors_for_sub, XSIZE*YSIZE*sizeof(float));
float *dev_y_coors_for_sub = NULL;
cudaMalloc(&dev_y_coors_for_sub, XSIZE*YSIZE*sizeof(float));
float *dev_num_points_per_pillar = NULL;
cudaMalloc(&dev_num_points_per_pillar, XSIZE*YSIZE*sizeof(float));
float *dev_x_coors_for_sub_shaped = NULL;
cudaMalloc(&dev_x_coors_for_sub_shaped, XSIZE*YSIZE*sizeof(float));
float *dev_y_coors_for_sub_shaped = NULL;
cudaMalloc(&dev_y_coors_for_sub_shaped, XSIZE*YSIZE*sizeof(float));
float *dev_pillar_feature_mask = NULL;
cudaMalloc(&dev_pillar_feature_mask, XSIZE*YSIZE*sizeof(float));
const int MAX_NUM_POINTS_PER_PILLAR = 1;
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
make_extra_network_input_kernel<<<gridBlock,threadBlock>>>(dev_x_coors_for_sub,dev_y_coors_for_sub,dev_num_points_per_pillar,dev_x_coors_for_sub_shaped,dev_y_coors_for_sub_shaped,dev_pillar_feature_mask,MAX_NUM_POINTS_PER_PILLAR);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
make_extra_network_input_kernel<<<gridBlock,threadBlock>>>(dev_x_coors_for_sub,dev_y_coors_for_sub,dev_num_points_per_pillar,dev_x_coors_for_sub_shaped,dev_y_coors_for_sub_shaped,dev_pillar_feature_mask,MAX_NUM_POINTS_PER_PILLAR);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
make_extra_network_input_kernel<<<gridBlock,threadBlock>>>(dev_x_coors_for_sub,dev_y_coors_for_sub,dev_num_points_per_pillar,dev_x_coors_for_sub_shaped,dev_y_coors_for_sub_shaped,dev_pillar_feature_mask,MAX_NUM_POINTS_PER_PILLAR);
cudaDeviceSynchronize();
}
cudaFree(dev_x_coors_for_sub);
cudaFree(dev_y_coors_for_sub);
cudaFree(dev_num_points_per_pillar);
cudaFree(dev_x_coors_for_sub_shaped);
cudaFree(dev_y_coors_for_sub_shaped);
cudaFree(dev_pillar_feature_mask);
}