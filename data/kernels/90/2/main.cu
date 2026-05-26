#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "convolution_backward_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024},{2,512},{4,256},{8,128},{16,64},{32,32},{64,16},{128,8},{256,4},{4,128},{8,64},{1024,1},{512,2}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p; int matrix_start = (argc > 1) ? strtol(argv[1], &p, 10) : 0;
int matrix_end = (argc > 2) ? strtol(argv[2], &p, 10) : 7;
for(int matrix_idx=matrix_start; matrix_idx<matrix_end; matrix_idx++){
for(int block_idx=0; block_idx<13; block_idx++){
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *y_h = NULL;
cudaMalloc(&y_h, XSIZE*YSIZE*sizeof(float));
float *filters = NULL;
cudaMalloc(&filters, XSIZE*YSIZE*sizeof(float));
float *vbias = NULL;
cudaMalloc(&vbias, XSIZE*YSIZE*sizeof(float));
float *target = NULL;
cudaMalloc(&target, XSIZE*YSIZE*sizeof(float));
float *y_v = NULL;
cudaMalloc(&y_v, XSIZE*YSIZE*sizeof(float));
int input_size = XSIZE*YSIZE;
int lu_padding = 1;
int channel_num = 1;
int feature_map_size = XSIZE*YSIZE;
int filter_num = 2;
int filter_size = XSIZE*YSIZE;
float *rnd_array = NULL;
cudaMalloc(&rnd_array, XSIZE*YSIZE*sizeof(float));
int rnd_num = 1;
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
cudaError_t err;
cudaFree(0);
convolution_backward_kernel<<<gridBlock,threadBlock>>>(y_h,filters,vbias,target,y_v,input_size,lu_padding,channel_num,feature_map_size,filter_num,filter_size,rnd_array,rnd_num);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
convolution_backward_kernel<<<gridBlock,threadBlock>>>(y_h,filters,vbias,target,y_v,input_size,lu_padding,channel_num,feature_map_size,filter_num,filter_size,rnd_array,rnd_num);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
convolution_backward_kernel<<<gridBlock,threadBlock>>>(y_h,filters,vbias,target,y_v,input_size,lu_padding,channel_num,feature_map_size,filter_num,filter_size,rnd_array,rnd_num);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(y_h);
cudaFree(filters);
cudaFree(vbias);
cudaFree(target);
cudaFree(y_v);
cudaFree(rnd_array);
}
}
}