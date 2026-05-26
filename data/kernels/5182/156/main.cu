#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "FullyConnectedUpdateMovingAveragesKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *weightsGradPtr = NULL;
cudaMalloc(&weightsGradPtr, XSIZE*YSIZE*sizeof(float));
float *biasGradPtr = NULL;
cudaMalloc(&biasGradPtr, XSIZE*YSIZE*sizeof(float));
float *weightsGradCurvePtr = NULL;
cudaMalloc(&weightsGradCurvePtr, XSIZE*YSIZE*sizeof(float));
float *biasGradCurvePtr = NULL;
cudaMalloc(&biasGradCurvePtr, XSIZE*YSIZE*sizeof(float));
float *avgWeightGradPtr = NULL;
cudaMalloc(&avgWeightGradPtr, XSIZE*YSIZE*sizeof(float));
float *avgBiasGradPtr = NULL;
cudaMalloc(&avgBiasGradPtr, XSIZE*YSIZE*sizeof(float));
float *avgWeightGradVarPtr = NULL;
cudaMalloc(&avgWeightGradVarPtr, XSIZE*YSIZE*sizeof(float));
float *avgBiasGradVarPtr = NULL;
cudaMalloc(&avgBiasGradVarPtr, XSIZE*YSIZE*sizeof(float));
float *avgWeightGradCurvePtr = NULL;
cudaMalloc(&avgWeightGradCurvePtr, XSIZE*YSIZE*sizeof(float));
float *avgBiasGradCurvePtr = NULL;
cudaMalloc(&avgBiasGradCurvePtr, XSIZE*YSIZE*sizeof(float));
float *avgWeightGradCurveVarPtr = NULL;
cudaMalloc(&avgWeightGradCurveVarPtr, XSIZE*YSIZE*sizeof(float));
float *avgBiasGradCurveVarPtr = NULL;
cudaMalloc(&avgBiasGradCurveVarPtr, XSIZE*YSIZE*sizeof(float));
float *weightMemorySizePtr = NULL;
cudaMalloc(&weightMemorySizePtr, XSIZE*YSIZE*sizeof(float));
float *biasMemorySizePtr = NULL;
cudaMalloc(&biasMemorySizePtr, XSIZE*YSIZE*sizeof(float));
float *dropoutMaskPtr = NULL;
cudaMalloc(&dropoutMaskPtr, XSIZE*YSIZE*sizeof(float));
int prevLayerSize = XSIZE*YSIZE;
int thisLayerSize = XSIZE*YSIZE;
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
FullyConnectedUpdateMovingAveragesKernel<<<gridBlock,threadBlock>>>(weightsGradPtr,biasGradPtr,weightsGradCurvePtr,biasGradCurvePtr,avgWeightGradPtr,avgBiasGradPtr,avgWeightGradVarPtr,avgBiasGradVarPtr,avgWeightGradCurvePtr,avgBiasGradCurvePtr,avgWeightGradCurveVarPtr,avgBiasGradCurveVarPtr,weightMemorySizePtr,biasMemorySizePtr,dropoutMaskPtr,prevLayerSize,thisLayerSize);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
FullyConnectedUpdateMovingAveragesKernel<<<gridBlock,threadBlock>>>(weightsGradPtr,biasGradPtr,weightsGradCurvePtr,biasGradCurvePtr,avgWeightGradPtr,avgBiasGradPtr,avgWeightGradVarPtr,avgBiasGradVarPtr,avgWeightGradCurvePtr,avgBiasGradCurvePtr,avgWeightGradCurveVarPtr,avgBiasGradCurveVarPtr,weightMemorySizePtr,biasMemorySizePtr,dropoutMaskPtr,prevLayerSize,thisLayerSize);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
FullyConnectedUpdateMovingAveragesKernel<<<gridBlock,threadBlock>>>(weightsGradPtr,biasGradPtr,weightsGradCurvePtr,biasGradCurvePtr,avgWeightGradPtr,avgBiasGradPtr,avgWeightGradVarPtr,avgBiasGradVarPtr,avgWeightGradCurvePtr,avgBiasGradCurvePtr,avgWeightGradCurveVarPtr,avgBiasGradCurveVarPtr,weightMemorySizePtr,biasMemorySizePtr,dropoutMaskPtr,prevLayerSize,thisLayerSize);
cudaDeviceSynchronize();
}
cudaFree(weightsGradPtr);
cudaFree(biasGradPtr);
cudaFree(weightsGradCurvePtr);
cudaFree(biasGradCurvePtr);
cudaFree(avgWeightGradPtr);
cudaFree(avgBiasGradPtr);
cudaFree(avgWeightGradVarPtr);
cudaFree(avgBiasGradVarPtr);
cudaFree(avgWeightGradCurvePtr);
cudaFree(avgBiasGradCurvePtr);
cudaFree(avgWeightGradCurveVarPtr);
cudaFree(avgBiasGradCurveVarPtr);
cudaFree(weightMemorySizePtr);
cudaFree(biasMemorySizePtr);
cudaFree(dropoutMaskPtr);
}