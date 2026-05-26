#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cuSearchDoublet.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int *nSpM = NULL;
cudaMalloc(&nSpM, XSIZE*YSIZE*sizeof(const int));
const float *spMmat = NULL;
cudaMalloc(&spMmat, XSIZE*YSIZE*sizeof(const float));
const int *nSpB = NULL;
cudaMalloc(&nSpB, XSIZE*YSIZE*sizeof(const int));
const float *spBmat = NULL;
cudaMalloc(&spBmat, XSIZE*YSIZE*sizeof(const float));
const int *nSpT = NULL;
cudaMalloc(&nSpT, XSIZE*YSIZE*sizeof(const int));
const float *spTmat = NULL;
cudaMalloc(&spTmat, XSIZE*YSIZE*sizeof(const float));
const float *deltaRMin = NULL;
cudaMalloc(&deltaRMin, XSIZE*YSIZE*sizeof(const float));
const float *deltaRMax = NULL;
cudaMalloc(&deltaRMax, XSIZE*YSIZE*sizeof(const float));
const float *cotThetaMax = NULL;
cudaMalloc(&cotThetaMax, XSIZE*YSIZE*sizeof(const float));
const float *collisionRegionMin = NULL;
cudaMalloc(&collisionRegionMin, XSIZE*YSIZE*sizeof(const float));
const float *collisionRegionMax = NULL;
cudaMalloc(&collisionRegionMax, XSIZE*YSIZE*sizeof(const float));
int *nSpMcomp = NULL;
cudaMalloc(&nSpMcomp, XSIZE*YSIZE*sizeof(int));
int *nSpBcompPerSpM_Max = NULL;
cudaMalloc(&nSpBcompPerSpM_Max, XSIZE*YSIZE*sizeof(int));
int *nSpTcompPerSpM_Max = NULL;
cudaMalloc(&nSpTcompPerSpM_Max, XSIZE*YSIZE*sizeof(int));
int *nSpBcompPerSpM = NULL;
cudaMalloc(&nSpBcompPerSpM, XSIZE*YSIZE*sizeof(int));
int *nSpTcompPerSpM = NULL;
cudaMalloc(&nSpTcompPerSpM, XSIZE*YSIZE*sizeof(int));
int *McompIndex = NULL;
cudaMalloc(&McompIndex, XSIZE*YSIZE*sizeof(int));
int *BcompIndex = NULL;
cudaMalloc(&BcompIndex, XSIZE*YSIZE*sizeof(int));
int *tmpBcompIndex = NULL;
cudaMalloc(&tmpBcompIndex, XSIZE*YSIZE*sizeof(int));
int *TcompIndex = NULL;
cudaMalloc(&TcompIndex, XSIZE*YSIZE*sizeof(int));
int *tmpTcompIndex = NULL;
cudaMalloc(&tmpTcompIndex, XSIZE*YSIZE*sizeof(int));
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
cuSearchDoublet<<<gridBlock,threadBlock>>>(nSpM,spMmat,nSpB,spBmat,nSpT,spTmat,deltaRMin,deltaRMax,cotThetaMax,collisionRegionMin,collisionRegionMax,nSpMcomp,nSpBcompPerSpM_Max,nSpTcompPerSpM_Max,nSpBcompPerSpM,nSpTcompPerSpM,McompIndex,BcompIndex,tmpBcompIndex,TcompIndex,tmpTcompIndex);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cuSearchDoublet<<<gridBlock,threadBlock>>>(nSpM,spMmat,nSpB,spBmat,nSpT,spTmat,deltaRMin,deltaRMax,cotThetaMax,collisionRegionMin,collisionRegionMax,nSpMcomp,nSpBcompPerSpM_Max,nSpTcompPerSpM_Max,nSpBcompPerSpM,nSpTcompPerSpM,McompIndex,BcompIndex,tmpBcompIndex,TcompIndex,tmpTcompIndex);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cuSearchDoublet<<<gridBlock,threadBlock>>>(nSpM,spMmat,nSpB,spBmat,nSpT,spTmat,deltaRMin,deltaRMax,cotThetaMax,collisionRegionMin,collisionRegionMax,nSpMcomp,nSpBcompPerSpM_Max,nSpTcompPerSpM_Max,nSpBcompPerSpM,nSpTcompPerSpM,McompIndex,BcompIndex,tmpBcompIndex,TcompIndex,tmpTcompIndex);
cudaDeviceSynchronize();
}
cudaFree(nSpM);
cudaFree(spMmat);
cudaFree(nSpB);
cudaFree(spBmat);
cudaFree(nSpT);
cudaFree(spTmat);
cudaFree(deltaRMin);
cudaFree(deltaRMax);
cudaFree(cotThetaMax);
cudaFree(collisionRegionMin);
cudaFree(collisionRegionMax);
cudaFree(nSpMcomp);
cudaFree(nSpBcompPerSpM_Max);
cudaFree(nSpTcompPerSpM_Max);
cudaFree(nSpBcompPerSpM);
cudaFree(nSpTcompPerSpM);
cudaFree(McompIndex);
cudaFree(BcompIndex);
cudaFree(tmpBcompIndex);
cudaFree(TcompIndex);
cudaFree(tmpTcompIndex);
}