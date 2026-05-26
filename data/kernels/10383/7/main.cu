#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "tonemap.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_x = NULL;
cudaMalloc(&d_x, XSIZE*YSIZE*sizeof(float));
float *d_y = NULL;
cudaMalloc(&d_y, XSIZE*YSIZE*sizeof(float));
float *d_log_Y = NULL;
cudaMalloc(&d_log_Y, XSIZE*YSIZE*sizeof(float));
float *d_cdf_norm = NULL;
cudaMalloc(&d_cdf_norm, XSIZE*YSIZE*sizeof(float));
float *d_r_new = NULL;
cudaMalloc(&d_r_new, XSIZE*YSIZE*sizeof(float));
float *d_g_new = NULL;
cudaMalloc(&d_g_new, XSIZE*YSIZE*sizeof(float));
float *d_b_new = NULL;
cudaMalloc(&d_b_new, XSIZE*YSIZE*sizeof(float));
float min_log_Y = 1;
float max_log_Y = 1;
float log_Y_range = 1;
int num_bins = 1;
int num_pixels_y = 1;
int num_pixels_x = 1;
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
tonemap<<<gridBlock,threadBlock>>>(d_x,d_y,d_log_Y,d_cdf_norm,d_r_new,d_g_new,d_b_new,min_log_Y,max_log_Y,log_Y_range,num_bins,num_pixels_y,num_pixels_x);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
tonemap<<<gridBlock,threadBlock>>>(d_x,d_y,d_log_Y,d_cdf_norm,d_r_new,d_g_new,d_b_new,min_log_Y,max_log_Y,log_Y_range,num_bins,num_pixels_y,num_pixels_x);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
tonemap<<<gridBlock,threadBlock>>>(d_x,d_y,d_log_Y,d_cdf_norm,d_r_new,d_g_new,d_b_new,min_log_Y,max_log_Y,log_Y_range,num_bins,num_pixels_y,num_pixels_x);
cudaDeviceSynchronize();
}
cudaFree(d_x);
cudaFree(d_y);
cudaFree(d_log_Y);
cudaFree(d_cdf_norm);
cudaFree(d_r_new);
cudaFree(d_g_new);
cudaFree(d_b_new);
}