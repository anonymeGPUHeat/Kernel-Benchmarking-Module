#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "patchmatch_r_argmax_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *conv = NULL;
cudaMalloc(&conv, XSIZE*YSIZE*sizeof(float));
float *target = NULL;
cudaMalloc(&target, XSIZE*YSIZE*sizeof(float));
float *match = NULL;
cudaMalloc(&match, XSIZE*YSIZE*sizeof(float));
int *correspondence = NULL;
cudaMalloc(&correspondence, XSIZE*YSIZE*sizeof(int));
int c1 = 1;
int h1 = 1;
int w1 = 1;
int h2 = 1;
int w2 = 1;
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
patchmatch_r_argmax_kernel<<<gridBlock,threadBlock>>>(conv,target,match,correspondence,c1,h1,w1,h2,w2);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
patchmatch_r_argmax_kernel<<<gridBlock,threadBlock>>>(conv,target,match,correspondence,c1,h1,w1,h2,w2);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
patchmatch_r_argmax_kernel<<<gridBlock,threadBlock>>>(conv,target,match,correspondence,c1,h1,w1,h2,w2);
cudaDeviceSynchronize();
}
cudaFree(conv);
cudaFree(target);
cudaFree(match);
cudaFree(correspondence);
}