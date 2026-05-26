#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "computeHessianListS0.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *trans_x = NULL;
cudaMalloc(&trans_x, XSIZE*YSIZE*sizeof(float));
float *trans_y = NULL;
cudaMalloc(&trans_y, XSIZE*YSIZE*sizeof(float));
float *trans_z = NULL;
cudaMalloc(&trans_z, XSIZE*YSIZE*sizeof(float));
int *valid_points = NULL;
cudaMalloc(&valid_points, XSIZE*YSIZE*sizeof(int));
int *starting_voxel_id = NULL;
cudaMalloc(&starting_voxel_id, XSIZE*YSIZE*sizeof(int));
int *voxel_id = NULL;
cudaMalloc(&voxel_id, XSIZE*YSIZE*sizeof(int));
int valid_points_num = 1;
double *centroid_x = NULL;
cudaMalloc(&centroid_x, XSIZE*YSIZE*sizeof(double));
double *centroid_y = NULL;
cudaMalloc(&centroid_y, XSIZE*YSIZE*sizeof(double));
double *centroid_z = NULL;
cudaMalloc(&centroid_z, XSIZE*YSIZE*sizeof(double));
double *icov00 = NULL;
cudaMalloc(&icov00, XSIZE*YSIZE*sizeof(double));
double *icov01 = NULL;
cudaMalloc(&icov01, XSIZE*YSIZE*sizeof(double));
double *icov02 = NULL;
cudaMalloc(&icov02, XSIZE*YSIZE*sizeof(double));
double *icov10 = NULL;
cudaMalloc(&icov10, XSIZE*YSIZE*sizeof(double));
double *icov11 = NULL;
cudaMalloc(&icov11, XSIZE*YSIZE*sizeof(double));
double *icov12 = NULL;
cudaMalloc(&icov12, XSIZE*YSIZE*sizeof(double));
double *icov20 = NULL;
cudaMalloc(&icov20, XSIZE*YSIZE*sizeof(double));
double *icov21 = NULL;
cudaMalloc(&icov21, XSIZE*YSIZE*sizeof(double));
double *icov22 = NULL;
cudaMalloc(&icov22, XSIZE*YSIZE*sizeof(double));
double *point_gradients0 = NULL;
cudaMalloc(&point_gradients0, XSIZE*YSIZE*sizeof(double));
double *point_gradients1 = NULL;
cudaMalloc(&point_gradients1, XSIZE*YSIZE*sizeof(double));
double *point_gradients2 = NULL;
cudaMalloc(&point_gradients2, XSIZE*YSIZE*sizeof(double));
double *tmp_hessian = NULL;
cudaMalloc(&tmp_hessian, XSIZE*YSIZE*sizeof(double));
int valid_voxel_num = 1;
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
computeHessianListS0<<<gridBlock,threadBlock>>>(trans_x,trans_y,trans_z,valid_points,starting_voxel_id,voxel_id,valid_points_num,centroid_x,centroid_y,centroid_z,icov00,icov01,icov02,icov10,icov11,icov12,icov20,icov21,icov22,point_gradients0,point_gradients1,point_gradients2,tmp_hessian,valid_voxel_num);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
computeHessianListS0<<<gridBlock,threadBlock>>>(trans_x,trans_y,trans_z,valid_points,starting_voxel_id,voxel_id,valid_points_num,centroid_x,centroid_y,centroid_z,icov00,icov01,icov02,icov10,icov11,icov12,icov20,icov21,icov22,point_gradients0,point_gradients1,point_gradients2,tmp_hessian,valid_voxel_num);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
computeHessianListS0<<<gridBlock,threadBlock>>>(trans_x,trans_y,trans_z,valid_points,starting_voxel_id,voxel_id,valid_points_num,centroid_x,centroid_y,centroid_z,icov00,icov01,icov02,icov10,icov11,icov12,icov20,icov21,icov22,point_gradients0,point_gradients1,point_gradients2,tmp_hessian,valid_voxel_num);
cudaDeviceSynchronize();
}
cudaFree(trans_x);
cudaFree(trans_y);
cudaFree(trans_z);
cudaFree(valid_points);
cudaFree(starting_voxel_id);
cudaFree(voxel_id);
cudaFree(centroid_x);
cudaFree(centroid_y);
cudaFree(centroid_z);
cudaFree(icov00);
cudaFree(icov01);
cudaFree(icov02);
cudaFree(icov10);
cudaFree(icov11);
cudaFree(icov12);
cudaFree(icov20);
cudaFree(icov21);
cudaFree(icov22);
cudaFree(point_gradients0);
cudaFree(point_gradients1);
cudaFree(point_gradients2);
cudaFree(tmp_hessian);
}