#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "check_collisions.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float x1_robot = 1;
float y1_robot = 1;
float x2_robot = 1;
float y2_robot = 1;
float *x1_obs = NULL;
cudaMalloc(&x1_obs, XSIZE*YSIZE*sizeof(float));
float *y1_obs = NULL;
cudaMalloc(&y1_obs, XSIZE*YSIZE*sizeof(float));
float *x2_obs = NULL;
cudaMalloc(&x2_obs, XSIZE*YSIZE*sizeof(float));
float *y2_obs = NULL;
cudaMalloc(&y2_obs, XSIZE*YSIZE*sizeof(float));
bool *collisions = NULL;
cudaMalloc(&collisions, XSIZE*YSIZE*sizeof(bool));
int *indexes = NULL;
cudaMalloc(&indexes, XSIZE*YSIZE*sizeof(int));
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
check_collisions<<<gridBlock,threadBlock>>>(x1_robot,y1_robot,x2_robot,y2_robot,x1_obs,y1_obs,x2_obs,y2_obs,collisions,indexes);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
check_collisions<<<gridBlock,threadBlock>>>(x1_robot,y1_robot,x2_robot,y2_robot,x1_obs,y1_obs,x2_obs,y2_obs,collisions,indexes);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
check_collisions<<<gridBlock,threadBlock>>>(x1_robot,y1_robot,x2_robot,y2_robot,x1_obs,y1_obs,x2_obs,y2_obs,collisions,indexes);
cudaDeviceSynchronize();
}
cudaFree(x1_obs);
cudaFree(y1_obs);
cudaFree(x2_obs);
cudaFree(y2_obs);
cudaFree(collisions);
cudaFree(indexes);
}