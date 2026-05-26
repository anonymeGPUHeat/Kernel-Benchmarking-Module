#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "computeDotProducts.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float3 *pDotProducts = NULL;
cudaMalloc(&pDotProducts, XSIZE*YSIZE*sizeof(float3));
size_t pSize = XSIZE*YSIZE;
int *pCandidates = NULL;
cudaMalloc(&pCandidates, XSIZE*YSIZE*sizeof(int));
size_t *pJumpLength = NULL;
cudaMalloc(&pJumpLength, XSIZE*YSIZE*sizeof(size_t));
size_t *pCandidateSize = NULL;
cudaMalloc(&pCandidateSize, XSIZE*YSIZE*sizeof(size_t));
size_t pNumberOfCandidates = 1;
int *pFeatureIdsNeighbor = NULL;
cudaMalloc(&pFeatureIdsNeighbor, XSIZE*YSIZE*sizeof(int));
float *pValuesNeighbor = NULL;
cudaMalloc(&pValuesNeighbor, XSIZE*YSIZE*sizeof(float));
size_t pMaxNnzNeighbor = 1;
size_t *pSizeNeighbor = NULL;
cudaMalloc(&pSizeNeighbor, XSIZE*YSIZE*sizeof(size_t));
int *pFeatureIdsInstance = NULL;
cudaMalloc(&pFeatureIdsInstance, XSIZE*YSIZE*sizeof(int));
float *pValuesInstance = NULL;
cudaMalloc(&pValuesInstance, XSIZE*YSIZE*sizeof(float));
size_t pMaxNnzInstance = 1;
size_t *pSizeInstance = NULL;
cudaMalloc(&pSizeInstance, XSIZE*YSIZE*sizeof(size_t));
float *pPreComputedDotProductsNeighbor = NULL;
cudaMalloc(&pPreComputedDotProductsNeighbor, XSIZE*YSIZE*sizeof(float));
float *pPreComputedDotProductsInstance = NULL;
cudaMalloc(&pPreComputedDotProductsInstance, XSIZE*YSIZE*sizeof(float));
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
computeDotProducts<<<gridBlock,threadBlock>>>(pDotProducts,pSize,pCandidates,pJumpLength,pCandidateSize,pNumberOfCandidates,pFeatureIdsNeighbor,pValuesNeighbor,pMaxNnzNeighbor,pSizeNeighbor,pFeatureIdsInstance,pValuesInstance,pMaxNnzInstance,pSizeInstance,pPreComputedDotProductsNeighbor,pPreComputedDotProductsInstance);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
computeDotProducts<<<gridBlock,threadBlock>>>(pDotProducts,pSize,pCandidates,pJumpLength,pCandidateSize,pNumberOfCandidates,pFeatureIdsNeighbor,pValuesNeighbor,pMaxNnzNeighbor,pSizeNeighbor,pFeatureIdsInstance,pValuesInstance,pMaxNnzInstance,pSizeInstance,pPreComputedDotProductsNeighbor,pPreComputedDotProductsInstance);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
computeDotProducts<<<gridBlock,threadBlock>>>(pDotProducts,pSize,pCandidates,pJumpLength,pCandidateSize,pNumberOfCandidates,pFeatureIdsNeighbor,pValuesNeighbor,pMaxNnzNeighbor,pSizeNeighbor,pFeatureIdsInstance,pValuesInstance,pMaxNnzInstance,pSizeInstance,pPreComputedDotProductsNeighbor,pPreComputedDotProductsInstance);
cudaDeviceSynchronize();
}
cudaFree(pDotProducts);
cudaFree(pCandidates);
cudaFree(pJumpLength);
cudaFree(pCandidateSize);
cudaFree(pFeatureIdsNeighbor);
cudaFree(pValuesNeighbor);
cudaFree(pSizeNeighbor);
cudaFree(pFeatureIdsInstance);
cudaFree(pValuesInstance);
cudaFree(pSizeInstance);
cudaFree(pPreComputedDotProductsNeighbor);
cudaFree(pPreComputedDotProductsInstance);
}