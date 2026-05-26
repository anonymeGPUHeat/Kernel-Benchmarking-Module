#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "rgb2hsl_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int img_size = XSIZE*YSIZE;
unsigned char *img_r = NULL;
cudaMalloc(&img_r, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *img_g = NULL;
cudaMalloc(&img_g, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *img_b = NULL;
cudaMalloc(&img_b, XSIZE*YSIZE*sizeof(unsigned char));
float *img_h = NULL;
cudaMalloc(&img_h, XSIZE*YSIZE*sizeof(float));
float *img_s = NULL;
cudaMalloc(&img_s, XSIZE*YSIZE*sizeof(float));
unsigned char *img_l = NULL;
cudaMalloc(&img_l, XSIZE*YSIZE*sizeof(unsigned char));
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
rgb2hsl_kernel<<<gridBlock,threadBlock>>>(img_size,img_r,img_g,img_b,img_h,img_s,img_l);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
rgb2hsl_kernel<<<gridBlock,threadBlock>>>(img_size,img_r,img_g,img_b,img_h,img_s,img_l);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
rgb2hsl_kernel<<<gridBlock,threadBlock>>>(img_size,img_r,img_g,img_b,img_h,img_s,img_l);
cudaDeviceSynchronize();
}
cudaFree(img_r);
cudaFree(img_g);
cudaFree(img_b);
cudaFree(img_h);
cudaFree(img_s);
cudaFree(img_l);
}