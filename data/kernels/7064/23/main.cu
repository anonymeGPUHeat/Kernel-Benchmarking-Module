#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "gGRUFastBackward.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *outState = NULL;
cudaMalloc(&outState, XSIZE*YSIZE*sizeof(float));
float *outXW = NULL;
cudaMalloc(&outXW, XSIZE*YSIZE*sizeof(float));
float *outSU = NULL;
cudaMalloc(&outSU, XSIZE*YSIZE*sizeof(float));
float *outB = NULL;
cudaMalloc(&outB, XSIZE*YSIZE*sizeof(float));
const float *state = NULL;
cudaMalloc(&state, XSIZE*YSIZE*sizeof(const float));
const float *xW = NULL;
cudaMalloc(&xW, XSIZE*YSIZE*sizeof(const float));
const float *sU = NULL;
cudaMalloc(&sU, XSIZE*YSIZE*sizeof(const float));
const float *b = NULL;
cudaMalloc(&b, XSIZE*YSIZE*sizeof(const float));
const float *mask = NULL;
cudaMalloc(&mask, XSIZE*YSIZE*sizeof(const float));
const float *adj = NULL;
cudaMalloc(&adj, XSIZE*YSIZE*sizeof(const float));
size_t rows = XSIZE;
size_t cols = YSIZE;
bool final = 1;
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
gGRUFastBackward<<<gridBlock,threadBlock>>>(outState,outXW,outSU,outB,state,xW,sU,b,mask,adj,rows,cols,final);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
gGRUFastBackward<<<gridBlock,threadBlock>>>(outState,outXW,outSU,outB,state,xW,sU,b,mask,adj,rows,cols,final);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
gGRUFastBackward<<<gridBlock,threadBlock>>>(outState,outXW,outSU,outB,state,xW,sU,b,mask,adj,rows,cols,final);
cudaDeviceSynchronize();
}
cudaFree(outState);
cudaFree(outXW);
cudaFree(outSU);
cudaFree(outB);
cudaFree(state);
cudaFree(xW);
cudaFree(sU);
cudaFree(b);
cudaFree(mask);
cudaFree(adj);
}