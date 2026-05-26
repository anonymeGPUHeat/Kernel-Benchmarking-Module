#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "wireless_src_pulse_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int step = 1;
double amp = 1;
double MAX_TIME = 1;
double TIME_STEP = 1;
int radius = 1;
int source_active = 1;
int src_x = 1;
int src_y = 1;
double *ua_gpu = NULL;
cudaMalloc(&ua_gpu, XSIZE*YSIZE*sizeof(double));
double *ub_gpu = NULL;
cudaMalloc(&ub_gpu, XSIZE*YSIZE*sizeof(double));
double *uc_gpu = NULL;
cudaMalloc(&uc_gpu, XSIZE*YSIZE*sizeof(double));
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
wireless_src_pulse_kernel<<<gridBlock,threadBlock>>>(step,amp,MAX_TIME,TIME_STEP,radius,source_active,src_x,src_y,ua_gpu,ub_gpu,uc_gpu);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
wireless_src_pulse_kernel<<<gridBlock,threadBlock>>>(step,amp,MAX_TIME,TIME_STEP,radius,source_active,src_x,src_y,ua_gpu,ub_gpu,uc_gpu);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
wireless_src_pulse_kernel<<<gridBlock,threadBlock>>>(step,amp,MAX_TIME,TIME_STEP,radius,source_active,src_x,src_y,ua_gpu,ub_gpu,uc_gpu);
cudaDeviceSynchronize();
}
cudaFree(ua_gpu);
cudaFree(ub_gpu);
cudaFree(uc_gpu);
}