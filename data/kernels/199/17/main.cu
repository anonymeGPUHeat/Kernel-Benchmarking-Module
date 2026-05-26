#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "bootstrap3.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int bins = 1;
int num_els = 1;
int num_boots = 1;
float *g_idata = NULL;
cudaMalloc(&g_idata, XSIZE*YSIZE*sizeof(float));
double *g_odata = NULL;
cudaMalloc(&g_odata, XSIZE*YSIZE*sizeof(double));
unsigned int *g_irand = NULL;
cudaMalloc(&g_irand, XSIZE*YSIZE*sizeof(unsigned int));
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
bootstrap3<<<gridBlock,threadBlock>>>(bins,num_els,num_boots,g_idata,g_odata,g_irand);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
bootstrap3<<<gridBlock,threadBlock>>>(bins,num_els,num_boots,g_idata,g_odata,g_irand);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
bootstrap3<<<gridBlock,threadBlock>>>(bins,num_els,num_boots,g_idata,g_odata,g_irand);
cudaDeviceSynchronize();
}
cudaFree(g_idata);
cudaFree(g_odata);
cudaFree(g_irand);
}