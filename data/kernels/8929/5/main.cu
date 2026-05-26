#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "writeSeedList.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int idxLimit = 1;
const int *gatewayIndexArray = NULL;
cudaMalloc(&gatewayIndexArray, XSIZE*YSIZE*sizeof(const int));
const int *indexArray = NULL;
cudaMalloc(&indexArray, XSIZE*YSIZE*sizeof(const int));
const int *seedWriteIndexArray = NULL;
cudaMalloc(&seedWriteIndexArray, XSIZE*YSIZE*sizeof(const int));
const int *cellSizeArray = NULL;
cudaMalloc(&cellSizeArray, XSIZE*YSIZE*sizeof(const int));
const int *tIDArray = NULL;
cudaMalloc(&tIDArray, XSIZE*YSIZE*sizeof(const int));
const int *tIndexArray = NULL;
cudaMalloc(&tIndexArray, XSIZE*YSIZE*sizeof(const int));
const int *qIDArray = NULL;
cudaMalloc(&qIDArray, XSIZE*YSIZE*sizeof(const int));
const int *qIndexArray = NULL;
cudaMalloc(&qIndexArray, XSIZE*YSIZE*sizeof(const int));
int *target_IDArray = NULL;
cudaMalloc(&target_IDArray, XSIZE*YSIZE*sizeof(int));
int *target_indexArray = NULL;
cudaMalloc(&target_indexArray, XSIZE*YSIZE*sizeof(int));
int *query_IDArray = NULL;
cudaMalloc(&query_IDArray, XSIZE*YSIZE*sizeof(int));
int *query_indexArray = NULL;
cudaMalloc(&query_indexArray, XSIZE*YSIZE*sizeof(int));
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
writeSeedList<<<gridBlock,threadBlock>>>(idxLimit,gatewayIndexArray,indexArray,seedWriteIndexArray,cellSizeArray,tIDArray,tIndexArray,qIDArray,qIndexArray,target_IDArray,target_indexArray,query_IDArray,query_indexArray);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
writeSeedList<<<gridBlock,threadBlock>>>(idxLimit,gatewayIndexArray,indexArray,seedWriteIndexArray,cellSizeArray,tIDArray,tIndexArray,qIDArray,qIndexArray,target_IDArray,target_indexArray,query_IDArray,query_indexArray);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
writeSeedList<<<gridBlock,threadBlock>>>(idxLimit,gatewayIndexArray,indexArray,seedWriteIndexArray,cellSizeArray,tIDArray,tIndexArray,qIDArray,qIndexArray,target_IDArray,target_indexArray,query_IDArray,query_indexArray);
cudaDeviceSynchronize();
}
cudaFree(gatewayIndexArray);
cudaFree(indexArray);
cudaFree(seedWriteIndexArray);
cudaFree(cellSizeArray);
cudaFree(tIDArray);
cudaFree(tIndexArray);
cudaFree(qIDArray);
cudaFree(qIndexArray);
cudaFree(target_IDArray);
cudaFree(target_indexArray);
cudaFree(query_IDArray);
cudaFree(query_indexArray);
}