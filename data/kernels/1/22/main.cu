#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "ftest.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int diagFlag = 1;
int p = 1;
int rows = XSIZE;
int colsx = 1;
int colsy = 1;
int rCols = 1;
int unrCols = 1;
float *obs = NULL;
cudaMalloc(&obs, XSIZE*YSIZE*sizeof(float));
int obsDim = 1;
float *rCoeffs = NULL;
cudaMalloc(&rCoeffs, XSIZE*YSIZE*sizeof(float));
int rCoeffsDim = 1;
float *unrCoeffs = NULL;
cudaMalloc(&unrCoeffs, XSIZE*YSIZE*sizeof(float));
int unrCoeffsDim = 1;
float *rdata = NULL;
cudaMalloc(&rdata, XSIZE*YSIZE*sizeof(float));
int rdataDim = 1;
float *unrdata = NULL;
cudaMalloc(&unrdata, XSIZE*YSIZE*sizeof(float));
int unrdataDim = 1;
float *dfStats = NULL;
cudaMalloc(&dfStats, XSIZE*YSIZE*sizeof(float));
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
ftest<<<gridBlock,threadBlock>>>(diagFlag,p,rows,colsx,colsy,rCols,unrCols,obs,obsDim,rCoeffs,rCoeffsDim,unrCoeffs,unrCoeffsDim,rdata,rdataDim,unrdata,unrdataDim,dfStats);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
ftest<<<gridBlock,threadBlock>>>(diagFlag,p,rows,colsx,colsy,rCols,unrCols,obs,obsDim,rCoeffs,rCoeffsDim,unrCoeffs,unrCoeffsDim,rdata,rdataDim,unrdata,unrdataDim,dfStats);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
ftest<<<gridBlock,threadBlock>>>(diagFlag,p,rows,colsx,colsy,rCols,unrCols,obs,obsDim,rCoeffs,rCoeffsDim,unrCoeffs,unrCoeffsDim,rdata,rdataDim,unrdata,unrdataDim,dfStats);
cudaDeviceSynchronize();
}
cudaFree(obs);
cudaFree(rCoeffs);
cudaFree(unrCoeffs);
cudaFree(rdata);
cudaFree(unrdata);
cudaFree(dfStats);
}