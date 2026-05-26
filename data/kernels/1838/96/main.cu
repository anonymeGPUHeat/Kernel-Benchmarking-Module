#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "normal_eqs_disparity_weighted_GPU.cu"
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
const float *d_disparity_compact = NULL;
cudaMalloc(&d_disparity_compact, XSIZE*YSIZE*sizeof(const float));
const float4 *d_Zbuffer_normals_compact = NULL;
cudaMalloc(&d_Zbuffer_normals_compact, XSIZE*YSIZE*sizeof(const float4));
const int *d_ind_disparity_Zbuffer = NULL;
cudaMalloc(&d_ind_disparity_Zbuffer, XSIZE*YSIZE*sizeof(const int));
float fx = 1;
float fy = 1;
float ox = 1;
float oy = 1;
float b = 2;
int n_cols = 1;
const int *d_n_values_disparity = NULL;
cudaMalloc(&d_n_values_disparity, XSIZE*YSIZE*sizeof(const int));
const int *d_start_ind_disparity = NULL;
cudaMalloc(&d_start_ind_disparity, XSIZE*YSIZE*sizeof(const int));
const float *d_abs_res_scales = NULL;
cudaMalloc(&d_abs_res_scales, XSIZE*YSIZE*sizeof(const float));
float w_disp = 1;
const float *d_dTR = NULL;
cudaMalloc(&d_dTR, XSIZE*YSIZE*sizeof(const float));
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
normal_eqs_disparity_weighted_GPU<<<gridBlock,threadBlock>>>(d_CD,d_disparity_compact,d_Zbuffer_normals_compact,d_ind_disparity_Zbuffer,fx,fy,ox,oy,b,n_cols,d_n_values_disparity,d_start_ind_disparity,d_abs_res_scales,w_disp,d_dTR);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
normal_eqs_disparity_weighted_GPU<<<gridBlock,threadBlock>>>(d_CD,d_disparity_compact,d_Zbuffer_normals_compact,d_ind_disparity_Zbuffer,fx,fy,ox,oy,b,n_cols,d_n_values_disparity,d_start_ind_disparity,d_abs_res_scales,w_disp,d_dTR);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
normal_eqs_disparity_weighted_GPU<<<gridBlock,threadBlock>>>(d_CD,d_disparity_compact,d_Zbuffer_normals_compact,d_ind_disparity_Zbuffer,fx,fy,ox,oy,b,n_cols,d_n_values_disparity,d_start_ind_disparity,d_abs_res_scales,w_disp,d_dTR);
cudaDeviceSynchronize();
}
cudaFree(d_CD);
cudaFree(d_disparity_compact);
cudaFree(d_Zbuffer_normals_compact);
cudaFree(d_ind_disparity_Zbuffer);
cudaFree(d_n_values_disparity);
cudaFree(d_start_ind_disparity);
cudaFree(d_abs_res_scales);
cudaFree(d_dTR);
}