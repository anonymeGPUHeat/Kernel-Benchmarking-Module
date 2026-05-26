#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "computePointGradients1.cu"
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
double *dj_ang = NULL;
cudaMalloc(&dj_ang, XSIZE*YSIZE*sizeof(double));
double *pg24 = NULL;
cudaMalloc(&pg24, XSIZE*YSIZE*sizeof(double));
double *pg05 = NULL;
cudaMalloc(&pg05, XSIZE*YSIZE*sizeof(double));
double *pg15 = NULL;
cudaMalloc(&pg15, XSIZE*YSIZE*sizeof(double));
double *pg25 = NULL;
cudaMalloc(&pg25, XSIZE*YSIZE*sizeof(double));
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
computePointGradients1<<<gridBlock,threadBlock>>>(x,y,z,points_num,valid_points,valid_points_num,dj_ang,pg24,pg05,pg15,pg25);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
computePointGradients1<<<gridBlock,threadBlock>>>(x,y,z,points_num,valid_points,valid_points_num,dj_ang,pg24,pg05,pg15,pg25);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
computePointGradients1<<<gridBlock,threadBlock>>>(x,y,z,points_num,valid_points,valid_points_num,dj_ang,pg24,pg05,pg15,pg25);
cudaDeviceSynchronize();
}
cudaFree(x);
cudaFree(y);
cudaFree(z);
cudaFree(valid_points);
cudaFree(dj_ang);
cudaFree(pg24);
cudaFree(pg05);
cudaFree(pg15);
cudaFree(pg25);
}