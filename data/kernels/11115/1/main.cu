#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "inject_Source.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int id = 1;
int ii = 1;
float *p = NULL;
cudaMalloc(&p, XSIZE*YSIZE*sizeof(float));
float *_tableS = NULL;
cudaMalloc(&_tableS, XSIZE*YSIZE*sizeof(float));
float *_sourceV = NULL;
cudaMalloc(&_sourceV, XSIZE*YSIZE*sizeof(float));
int *_locsS = NULL;
cudaMalloc(&_locsS, XSIZE*YSIZE*sizeof(int));
int _dir = 1;
int _jt = 1;
int _ntSrc = 1;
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
inject_Source<<<gridBlock,threadBlock>>>(id,ii,p,_tableS,_sourceV,_locsS,_dir,_jt,_ntSrc);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
inject_Source<<<gridBlock,threadBlock>>>(id,ii,p,_tableS,_sourceV,_locsS,_dir,_jt,_ntSrc);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
inject_Source<<<gridBlock,threadBlock>>>(id,ii,p,_tableS,_sourceV,_locsS,_dir,_jt,_ntSrc);
cudaDeviceSynchronize();
}
cudaFree(p);
cudaFree(_tableS);
cudaFree(_sourceV);
cudaFree(_locsS);
}