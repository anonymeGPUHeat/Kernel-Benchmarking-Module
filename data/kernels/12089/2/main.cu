#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "order10Kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *device_X_Total = NULL;
cudaMalloc(&device_X_Total, XSIZE*YSIZE*sizeof(double));
double *device_X_Not = NULL;
cudaMalloc(&device_X_Not, XSIZE*YSIZE*sizeof(double));
double *device_F_Not = NULL;
cudaMalloc(&device_F_Not, XSIZE*YSIZE*sizeof(double));
double h = YSIZE;
double *device_f = NULL;
cudaMalloc(&device_f, XSIZE*YSIZE*sizeof(double));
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
order10Kernel<<<gridBlock,threadBlock>>>(device_X_Total,device_X_Not,device_F_Not,h,device_f);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
order10Kernel<<<gridBlock,threadBlock>>>(device_X_Total,device_X_Not,device_F_Not,h,device_f);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
order10Kernel<<<gridBlock,threadBlock>>>(device_X_Total,device_X_Not,device_F_Not,h,device_f);
cudaDeviceSynchronize();
}
cudaFree(device_X_Total);
cudaFree(device_X_Not);
cudaFree(device_F_Not);
cudaFree(device_f);
}