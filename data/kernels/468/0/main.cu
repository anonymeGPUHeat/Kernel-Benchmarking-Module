#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "blending_pairs.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *a = NULL;
cudaMalloc(&a, XSIZE*YSIZE*sizeof(float));
float *b = NULL;
cudaMalloc(&b, XSIZE*YSIZE*sizeof(float));
float *c = NULL;
cudaMalloc(&c, XSIZE*YSIZE*sizeof(float));
float *d = NULL;
cudaMalloc(&d, XSIZE*YSIZE*sizeof(float));
float *wei = NULL;
cudaMalloc(&wei, XSIZE*YSIZE*sizeof(float));
int width = XSIZE;
int height = YSIZE;
int w = XSIZE;
float A = 2;
float error_lm = 1;
float error_mm = 1;
int class_num = 1;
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
blending_pairs<<<gridBlock,threadBlock>>>(a,b,c,d,wei,width,height,w,A,error_lm,error_mm,class_num);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
blending_pairs<<<gridBlock,threadBlock>>>(a,b,c,d,wei,width,height,w,A,error_lm,error_mm,class_num);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
blending_pairs<<<gridBlock,threadBlock>>>(a,b,c,d,wei,width,height,w,A,error_lm,error_mm,class_num);
cudaDeviceSynchronize();
}
cudaFree(a);
cudaFree(b);
cudaFree(c);
cudaFree(d);
cudaFree(wei);
}