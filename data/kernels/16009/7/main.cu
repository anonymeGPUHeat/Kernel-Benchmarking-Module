#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "ApplyWeighting.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024},{2,512},{4,256},{8,128},{16,64},{32,32},{64,16},{128,8},{256,4},{512,2},{1024,1},{4,128},{8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p; int matrix_start = (argc > 1) ? strtol(argv[1], &p, 10) : 0;
int matrix_end = (argc > 2) ? strtol(argv[2], &p, 10) : 7;
for(int matrix_idx=matrix_start; matrix_idx<matrix_end; matrix_idx++){
for(int block_idx=0; block_idx<13; block_idx++){
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float3 __restrict__ *inOutImg = NULL;
cudaMalloc(&inOutImg, XSIZE*YSIZE*sizeof(float3 __restrict__));
float3 __restrict__ *finalImg = NULL;
cudaMalloc(&finalImg, XSIZE*YSIZE*sizeof(float3 __restrict__));
float3 __restrict__ *weight = NULL;
cudaMalloc(&weight, XSIZE*YSIZE*sizeof(float3 __restrict__));
int imgWidth = XSIZE;
int imgHeight = YSIZE;
int imgPitch = 2;
float threshold = 1;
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
ApplyWeighting<<<gridBlock,threadBlock>>>(inOutImg,finalImg,weight,imgWidth,imgHeight,imgPitch,threshold);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Kernel launch failed: %s\\n", cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
ApplyWeighting<<<gridBlock,threadBlock>>>(inOutImg,finalImg,weight,imgWidth,imgHeight,imgPitch,threshold);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup kernel launch failed: %s\\n", cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
ApplyWeighting<<<gridBlock,threadBlock>>>(inOutImg,finalImg,weight,imgWidth,imgHeight,imgPitch,threshold);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled kernel launch failed: %s\\n", cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(inOutImg);
cudaFree(finalImg);
cudaFree(weight);
}
}
}