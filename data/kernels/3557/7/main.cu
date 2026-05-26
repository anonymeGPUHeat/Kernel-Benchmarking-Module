#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cudaSToOutput_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
unsigned int nbProposals = 1;
const unsigned int scoreIdx = 1;
const unsigned int nbCls = 1;
const unsigned int nbOutputs = 1;
const unsigned int maxParts = 1;
const unsigned int maxTemplates = 1;
bool generateParts = 1;
bool generateTemplates = 1;
const unsigned int *numPartsPerClass = NULL;
cudaMalloc(&numPartsPerClass, XSIZE*YSIZE*sizeof(const unsigned int));
const unsigned int *numTemplatesPerClass = NULL;
cudaMalloc(&numTemplatesPerClass, XSIZE*YSIZE*sizeof(const unsigned int));
const int *maxCls = NULL;
cudaMalloc(&maxCls, XSIZE*YSIZE*sizeof(const int));
const float *inputs = NULL;
cudaMalloc(&inputs, XSIZE*YSIZE*sizeof(const float));
const int *predictionIndex = NULL;
cudaMalloc(&predictionIndex, XSIZE*YSIZE*sizeof(const int));
const float *partsPrediction = NULL;
cudaMalloc(&partsPrediction, XSIZE*YSIZE*sizeof(const float));
const float *partsVisibilityPrediction = NULL;
cudaMalloc(&partsVisibilityPrediction, XSIZE*YSIZE*sizeof(const float));
const float *templatesPrediction = NULL;
cudaMalloc(&templatesPrediction, XSIZE*YSIZE*sizeof(const float));
float *outputs = NULL;
cudaMalloc(&outputs, XSIZE*YSIZE*sizeof(float));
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
cudaSToOutput_kernel<<<gridBlock,threadBlock>>>(nbProposals,scoreIdx,nbCls,nbOutputs,maxParts,maxTemplates,generateParts,generateTemplates,numPartsPerClass,numTemplatesPerClass,maxCls,inputs,predictionIndex,partsPrediction,partsVisibilityPrediction,templatesPrediction,outputs);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cudaSToOutput_kernel<<<gridBlock,threadBlock>>>(nbProposals,scoreIdx,nbCls,nbOutputs,maxParts,maxTemplates,generateParts,generateTemplates,numPartsPerClass,numTemplatesPerClass,maxCls,inputs,predictionIndex,partsPrediction,partsVisibilityPrediction,templatesPrediction,outputs);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cudaSToOutput_kernel<<<gridBlock,threadBlock>>>(nbProposals,scoreIdx,nbCls,nbOutputs,maxParts,maxTemplates,generateParts,generateTemplates,numPartsPerClass,numTemplatesPerClass,maxCls,inputs,predictionIndex,partsPrediction,partsVisibilityPrediction,templatesPrediction,outputs);
cudaDeviceSynchronize();
}
cudaFree(numPartsPerClass);
cudaFree(numTemplatesPerClass);
cudaFree(maxCls);
cudaFree(inputs);
cudaFree(predictionIndex);
cudaFree(partsPrediction);
cudaFree(partsVisibilityPrediction);
cudaFree(templatesPrediction);
cudaFree(outputs);
}