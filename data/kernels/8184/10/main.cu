#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "d_sct_axinterp.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *sct3d = NULL;
cudaMalloc(&sct3d, XSIZE*YSIZE*sizeof(float));
const float *scts1 = NULL;
cudaMalloc(&scts1, XSIZE*YSIZE*sizeof(const float));
const int4 *sctaxR = NULL;
cudaMalloc(&sctaxR, XSIZE*YSIZE*sizeof(const int4));
const float4 *sctaxW = NULL;
cudaMalloc(&sctaxW, XSIZE*YSIZE*sizeof(const float4));
const short *sn1_sn11 = NULL;
cudaMalloc(&sn1_sn11, XSIZE*YSIZE*sizeof(const short));
int NBIN = 1;
int NSN1 = 1;
int SPN = 1;
int offtof = 1;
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
d_sct_axinterp<<<gridBlock,threadBlock>>>(sct3d,scts1,sctaxR,sctaxW,sn1_sn11,NBIN,NSN1,SPN,offtof);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
d_sct_axinterp<<<gridBlock,threadBlock>>>(sct3d,scts1,sctaxR,sctaxW,sn1_sn11,NBIN,NSN1,SPN,offtof);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
d_sct_axinterp<<<gridBlock,threadBlock>>>(sct3d,scts1,sctaxR,sctaxW,sn1_sn11,NBIN,NSN1,SPN,offtof);
cudaDeviceSynchronize();
}
cudaFree(sct3d);
cudaFree(scts1);
cudaFree(sctaxR);
cudaFree(sctaxW);
cudaFree(sn1_sn11);
}