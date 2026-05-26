#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "patchmatch2_conv_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *A = NULL;
cudaMalloc(&A, XSIZE*YSIZE*sizeof(float));
float *B = NULL;
cudaMalloc(&B, XSIZE*YSIZE*sizeof(float));
float *AP = NULL;
cudaMalloc(&AP, XSIZE*YSIZE*sizeof(float));
float *BP = NULL;
cudaMalloc(&BP, XSIZE*YSIZE*sizeof(float));
float *conv = NULL;
cudaMalloc(&conv, XSIZE*YSIZE*sizeof(float));
int *prev_corrAB_upsampled = NULL;
cudaMalloc(&prev_corrAB_upsampled, XSIZE*YSIZE*sizeof(int));
int patch = 1;
int s_rad = 1;
int c = 2;
int h = YSIZE;
int w = XSIZE;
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
patchmatch2_conv_kernel<<<gridBlock,threadBlock>>>(A,B,AP,BP,conv,prev_corrAB_upsampled,patch,s_rad,c,h,w);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
patchmatch2_conv_kernel<<<gridBlock,threadBlock>>>(A,B,AP,BP,conv,prev_corrAB_upsampled,patch,s_rad,c,h,w);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
patchmatch2_conv_kernel<<<gridBlock,threadBlock>>>(A,B,AP,BP,conv,prev_corrAB_upsampled,patch,s_rad,c,h,w);
cudaDeviceSynchronize();
}
cudaFree(A);
cudaFree(B);
cudaFree(AP);
cudaFree(BP);
cudaFree(conv);
cudaFree(prev_corrAB_upsampled);
}