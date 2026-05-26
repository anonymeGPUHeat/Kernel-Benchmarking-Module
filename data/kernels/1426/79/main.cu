#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "computePointHessian0.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *x = NULL;
cudaMalloc(&x, XSIZE*YSIZE*sizeof(float));
float *y = NULL;
cudaMalloc(&y, XSIZE*YSIZE*sizeof(float));
float *z = NULL;
cudaMalloc(&z, XSIZE*YSIZE*sizeof(float));
int points_num = 1;
int *valid_points = NULL;
cudaMalloc(&valid_points, XSIZE*YSIZE*sizeof(int));
int valid_points_num = 1;
double *dh_ang = NULL;
cudaMalloc(&dh_ang, XSIZE*YSIZE*sizeof(double));
double *ph93 = NULL;
cudaMalloc(&ph93, XSIZE*YSIZE*sizeof(double));
double *ph103 = NULL;
cudaMalloc(&ph103, XSIZE*YSIZE*sizeof(double));
double *ph113 = NULL;
cudaMalloc(&ph113, XSIZE*YSIZE*sizeof(double));
double *ph123 = NULL;
cudaMalloc(&ph123, XSIZE*YSIZE*sizeof(double));
double *ph94 = NULL;
cudaMalloc(&ph94, XSIZE*YSIZE*sizeof(double));
double *ph133 = NULL;
cudaMalloc(&ph133, XSIZE*YSIZE*sizeof(double));
double *ph104 = NULL;
cudaMalloc(&ph104, XSIZE*YSIZE*sizeof(double));
double *ph143 = NULL;
cudaMalloc(&ph143, XSIZE*YSIZE*sizeof(double));
double *ph114 = NULL;
cudaMalloc(&ph114, XSIZE*YSIZE*sizeof(double));
double *ph153 = NULL;
cudaMalloc(&ph153, XSIZE*YSIZE*sizeof(double));
double *ph95 = NULL;
cudaMalloc(&ph95, XSIZE*YSIZE*sizeof(double));
double *ph163 = NULL;
cudaMalloc(&ph163, XSIZE*YSIZE*sizeof(double));
double *ph105 = NULL;
cudaMalloc(&ph105, XSIZE*YSIZE*sizeof(double));
double *ph173 = NULL;
cudaMalloc(&ph173, XSIZE*YSIZE*sizeof(double));
double *ph115 = NULL;
cudaMalloc(&ph115, XSIZE*YSIZE*sizeof(double));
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
computePointHessian0<<<gridBlock,threadBlock>>>(x,y,z,points_num,valid_points,valid_points_num,dh_ang,ph93,ph103,ph113,ph123,ph94,ph133,ph104,ph143,ph114,ph153,ph95,ph163,ph105,ph173,ph115);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
computePointHessian0<<<gridBlock,threadBlock>>>(x,y,z,points_num,valid_points,valid_points_num,dh_ang,ph93,ph103,ph113,ph123,ph94,ph133,ph104,ph143,ph114,ph153,ph95,ph163,ph105,ph173,ph115);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
computePointHessian0<<<gridBlock,threadBlock>>>(x,y,z,points_num,valid_points,valid_points_num,dh_ang,ph93,ph103,ph113,ph123,ph94,ph133,ph104,ph143,ph114,ph153,ph95,ph163,ph105,ph173,ph115);
cudaDeviceSynchronize();
}
cudaFree(x);
cudaFree(y);
cudaFree(z);
cudaFree(valid_points);
cudaFree(dh_ang);
cudaFree(ph93);
cudaFree(ph103);
cudaFree(ph113);
cudaFree(ph123);
cudaFree(ph94);
cudaFree(ph133);
cudaFree(ph104);
cudaFree(ph143);
cudaFree(ph114);
cudaFree(ph153);
cudaFree(ph95);
cudaFree(ph163);
cudaFree(ph105);
cudaFree(ph173);
cudaFree(ph115);
}