#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "create_bin_expimages.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
char *acExpDetImages = NULL;
cudaMalloc(&acExpDetImages, XSIZE*YSIZE*sizeof(char));
const int *aiDetStartIdx = NULL;
cudaMalloc(&aiDetStartIdx, XSIZE*YSIZE*sizeof(const int));
const float *afDetInfo = NULL;
cudaMalloc(&afDetInfo, XSIZE*YSIZE*sizeof(const float));
const int iNDet = 1;
const int iNRot = 1;
const int *aiDetIndex = NULL;
cudaMalloc(&aiDetIndex, XSIZE*YSIZE*sizeof(const int));
const int *aiRotN = NULL;
cudaMalloc(&aiRotN, XSIZE*YSIZE*sizeof(const int));
const int *aiJExp = NULL;
cudaMalloc(&aiJExp, XSIZE*YSIZE*sizeof(const int));
const int *aiKExp = NULL;
cudaMalloc(&aiKExp, XSIZE*YSIZE*sizeof(const int));
int const iNPeak = 1;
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
create_bin_expimages<<<gridBlock,threadBlock>>>(acExpDetImages,aiDetStartIdx,afDetInfo,iNDet,iNRot,aiDetIndex,aiRotN,aiJExp,aiKExp,iNPeak);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
create_bin_expimages<<<gridBlock,threadBlock>>>(acExpDetImages,aiDetStartIdx,afDetInfo,iNDet,iNRot,aiDetIndex,aiRotN,aiJExp,aiKExp,iNPeak);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
create_bin_expimages<<<gridBlock,threadBlock>>>(acExpDetImages,aiDetStartIdx,afDetInfo,iNDet,iNRot,aiDetIndex,aiRotN,aiJExp,aiKExp,iNPeak);
cudaDeviceSynchronize();
}
cudaFree(acExpDetImages);
cudaFree(aiDetStartIdx);
cudaFree(afDetInfo);
cudaFree(aiDetIndex);
cudaFree(aiRotN);
cudaFree(aiJExp);
cudaFree(aiKExp);
}