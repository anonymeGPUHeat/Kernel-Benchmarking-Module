#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "get_mi.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int nbins = 1;
int nsamples = 1;
int nx = 1;
float *x_bin_scores = NULL;
cudaMalloc(&x_bin_scores, XSIZE*YSIZE*sizeof(float));
int pitch_x_bin_scores = 2;
float *entropies_x = NULL;
cudaMalloc(&entropies_x, XSIZE*YSIZE*sizeof(float));
int ny = 1;
float *y_bin_scores = NULL;
cudaMalloc(&y_bin_scores, XSIZE*YSIZE*sizeof(float));
int pitch_y_bin_scores = 2;
float *entropies_y = NULL;
cudaMalloc(&entropies_y, XSIZE*YSIZE*sizeof(float));
float *mis = NULL;
cudaMalloc(&mis, XSIZE*YSIZE*sizeof(float));
int pitch_mis = 2;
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
get_mi<<<gridBlock,threadBlock>>>(nbins,nsamples,nx,x_bin_scores,pitch_x_bin_scores,entropies_x,ny,y_bin_scores,pitch_y_bin_scores,entropies_y,mis,pitch_mis);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
get_mi<<<gridBlock,threadBlock>>>(nbins,nsamples,nx,x_bin_scores,pitch_x_bin_scores,entropies_x,ny,y_bin_scores,pitch_y_bin_scores,entropies_y,mis,pitch_mis);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
get_mi<<<gridBlock,threadBlock>>>(nbins,nsamples,nx,x_bin_scores,pitch_x_bin_scores,entropies_x,ny,y_bin_scores,pitch_y_bin_scores,entropies_y,mis,pitch_mis);
cudaDeviceSynchronize();
}
cudaFree(x_bin_scores);
cudaFree(entropies_x);
cudaFree(y_bin_scores);
cudaFree(entropies_y);
cudaFree(mis);
}