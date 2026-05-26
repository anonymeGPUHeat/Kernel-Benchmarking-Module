#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "normal_eqs_disparity_multicam_GPU.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_CD = NULL;
cudaMalloc(&d_CD, XSIZE*YSIZE*sizeof(float));
float *d_disparity_compact = NULL;
cudaMalloc(&d_disparity_compact, XSIZE*YSIZE*sizeof(float));
float4 *d_Zbuffer_normals_compact = NULL;
cudaMalloc(&d_Zbuffer_normals_compact, XSIZE*YSIZE*sizeof(float4));
int *d_ind_disparity_Zbuffer = NULL;
cudaMalloc(&d_ind_disparity_Zbuffer, XSIZE*YSIZE*sizeof(int));
const float *d_focal_length = NULL;
cudaMalloc(&d_focal_length, XSIZE*YSIZE*sizeof(const float));
const float *d_nodal_point_x = NULL;
cudaMalloc(&d_nodal_point_x, XSIZE*YSIZE*sizeof(const float));
const float *d_nodal_point_y = NULL;
cudaMalloc(&d_nodal_point_y, XSIZE*YSIZE*sizeof(const float));
const float *d_baseline = NULL;
cudaMalloc(&d_baseline, XSIZE*YSIZE*sizeof(const float));
const int *d_n_cols = NULL;
cudaMalloc(&d_n_cols, XSIZE*YSIZE*sizeof(const int));
const int *d_n_values_disparity = NULL;
cudaMalloc(&d_n_values_disparity, XSIZE*YSIZE*sizeof(const int));
const int *d_start_ind_disparity = NULL;
cudaMalloc(&d_start_ind_disparity, XSIZE*YSIZE*sizeof(const int));
const int *d_pixel_ind_offset = NULL;
cudaMalloc(&d_pixel_ind_offset, XSIZE*YSIZE*sizeof(const int));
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
normal_eqs_disparity_multicam_GPU<<<gridBlock,threadBlock>>>(d_CD,d_disparity_compact,d_Zbuffer_normals_compact,d_ind_disparity_Zbuffer,d_focal_length,d_nodal_point_x,d_nodal_point_y,d_baseline,d_n_cols,d_n_values_disparity,d_start_ind_disparity,d_pixel_ind_offset);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
normal_eqs_disparity_multicam_GPU<<<gridBlock,threadBlock>>>(d_CD,d_disparity_compact,d_Zbuffer_normals_compact,d_ind_disparity_Zbuffer,d_focal_length,d_nodal_point_x,d_nodal_point_y,d_baseline,d_n_cols,d_n_values_disparity,d_start_ind_disparity,d_pixel_ind_offset);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
normal_eqs_disparity_multicam_GPU<<<gridBlock,threadBlock>>>(d_CD,d_disparity_compact,d_Zbuffer_normals_compact,d_ind_disparity_Zbuffer,d_focal_length,d_nodal_point_x,d_nodal_point_y,d_baseline,d_n_cols,d_n_values_disparity,d_start_ind_disparity,d_pixel_ind_offset);
cudaDeviceSynchronize();
}
cudaFree(d_CD);
cudaFree(d_disparity_compact);
cudaFree(d_Zbuffer_normals_compact);
cudaFree(d_ind_disparity_Zbuffer);
cudaFree(d_focal_length);
cudaFree(d_nodal_point_x);
cudaFree(d_nodal_point_y);
cudaFree(d_baseline);
cudaFree(d_n_cols);
cudaFree(d_n_values_disparity);
cudaFree(d_start_ind_disparity);
cudaFree(d_pixel_ind_offset);
}