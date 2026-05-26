#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cudaSNormalizeROIs_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
unsigned int inputSizeX = 1;
unsigned int inputSizeY = 1;
unsigned int nbProposals = 1;
unsigned int batchSize = 1;
unsigned int scoreIdx = 1;
unsigned int nbCls = 1;
unsigned int maxParts = 1;
unsigned int maxTemplates = 1;
bool keepMax = 1;
bool generateParts = 1;
bool generateTemplates = 1;
const float normX = 1;
const float normY = 1;
const float *means = NULL;
cudaMalloc(&means, XSIZE*YSIZE*sizeof(const float));
const float *std = NULL;
cudaMalloc(&std, XSIZE*YSIZE*sizeof(const float));
const unsigned int *numPartsPerClass = NULL;
cudaMalloc(&numPartsPerClass, XSIZE*YSIZE*sizeof(const unsigned int));
const unsigned int *numTemplatesPerClass = NULL;
cudaMalloc(&numTemplatesPerClass, XSIZE*YSIZE*sizeof(const unsigned int));
const float *ROIRef = NULL;
cudaMalloc(&ROIRef, XSIZE*YSIZE*sizeof(const float));
const float *ROIEst = NULL;
cudaMalloc(&ROIEst, XSIZE*YSIZE*sizeof(const float));
const float *ValuesEst = NULL;
cudaMalloc(&ValuesEst, XSIZE*YSIZE*sizeof(const float));
const float *partsEst = NULL;
cudaMalloc(&partsEst, XSIZE*YSIZE*sizeof(const float));
const float *partsVisibilityEst = NULL;
cudaMalloc(&partsVisibilityEst, XSIZE*YSIZE*sizeof(const float));
const float *templatesEst = NULL;
cudaMalloc(&templatesEst, XSIZE*YSIZE*sizeof(const float));
float *outputs = NULL;
cudaMalloc(&outputs, XSIZE*YSIZE*sizeof(float));
int *argMax = NULL;
cudaMalloc(&argMax, XSIZE*YSIZE*sizeof(int));
float *partsPrediction = NULL;
cudaMalloc(&partsPrediction, XSIZE*YSIZE*sizeof(float));
float *partsVisibilityPrediction = NULL;
cudaMalloc(&partsVisibilityPrediction, XSIZE*YSIZE*sizeof(float));
float *templatesPrediction = NULL;
cudaMalloc(&templatesPrediction, XSIZE*YSIZE*sizeof(float));
float scoreThreshold = 1;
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
cudaSNormalizeROIs_kernel<<<gridBlock,threadBlock>>>(inputSizeX,inputSizeY,nbProposals,batchSize,scoreIdx,nbCls,maxParts,maxTemplates,keepMax,generateParts,generateTemplates,normX,normY,means,std,numPartsPerClass,numTemplatesPerClass,ROIRef,ROIEst,ValuesEst,partsEst,partsVisibilityEst,templatesEst,outputs,argMax,partsPrediction,partsVisibilityPrediction,templatesPrediction,scoreThreshold);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cudaSNormalizeROIs_kernel<<<gridBlock,threadBlock>>>(inputSizeX,inputSizeY,nbProposals,batchSize,scoreIdx,nbCls,maxParts,maxTemplates,keepMax,generateParts,generateTemplates,normX,normY,means,std,numPartsPerClass,numTemplatesPerClass,ROIRef,ROIEst,ValuesEst,partsEst,partsVisibilityEst,templatesEst,outputs,argMax,partsPrediction,partsVisibilityPrediction,templatesPrediction,scoreThreshold);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cudaSNormalizeROIs_kernel<<<gridBlock,threadBlock>>>(inputSizeX,inputSizeY,nbProposals,batchSize,scoreIdx,nbCls,maxParts,maxTemplates,keepMax,generateParts,generateTemplates,normX,normY,means,std,numPartsPerClass,numTemplatesPerClass,ROIRef,ROIEst,ValuesEst,partsEst,partsVisibilityEst,templatesEst,outputs,argMax,partsPrediction,partsVisibilityPrediction,templatesPrediction,scoreThreshold);
cudaDeviceSynchronize();
}
cudaFree(means);
cudaFree(std);
cudaFree(numPartsPerClass);
cudaFree(numTemplatesPerClass);
cudaFree(ROIRef);
cudaFree(ROIEst);
cudaFree(ValuesEst);
cudaFree(partsEst);
cudaFree(partsVisibilityEst);
cudaFree(templatesEst);
cudaFree(outputs);
cudaFree(argMax);
cudaFree(partsPrediction);
cudaFree(partsVisibilityPrediction);
cudaFree(templatesPrediction);
}