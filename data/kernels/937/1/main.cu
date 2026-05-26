#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "yuv2rgb_gpu_son.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
unsigned char *d_y = NULL;
cudaMalloc(&d_y, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *d_u = NULL;
cudaMalloc(&d_u, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *d_v = NULL;
cudaMalloc(&d_v, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *d_r = NULL;
cudaMalloc(&d_r, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *d_g = NULL;
cudaMalloc(&d_g, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *d_b = NULL;
cudaMalloc(&d_b, XSIZE*YSIZE*sizeof(unsigned char));
int size = XSIZE*YSIZE;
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
yuv2rgb_gpu_son<<<gridBlock,threadBlock>>>(d_y,d_u,d_v,d_r,d_g,d_b,size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
yuv2rgb_gpu_son<<<gridBlock,threadBlock>>>(d_y,d_u,d_v,d_r,d_g,d_b,size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
yuv2rgb_gpu_son<<<gridBlock,threadBlock>>>(d_y,d_u,d_v,d_r,d_g,d_b,size);
cudaDeviceSynchronize();
}
cudaFree(d_y);
cudaFree(d_u);
cudaFree(d_v);
cudaFree(d_r);
cudaFree(d_g);
cudaFree(d_b);
}