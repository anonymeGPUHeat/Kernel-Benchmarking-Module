#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "FullyConnectedCurvatureKernel.cu"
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
float *shiftedWeightsPtr = NULL;
cudaMalloc(&shiftedWeightsPtr, XSIZE*YSIZE*sizeof(float));
float *shiftedBiasPtr = NULL;
cudaMalloc(&shiftedBiasPtr, XSIZE*YSIZE*sizeof(float));
float *avgWeightGradPtr = NULL;
cudaMalloc(&avgWeightGradPtr, XSIZE*YSIZE*sizeof(float));
float *avgBiasGradPtr = NULL;
cudaMalloc(&avgBiasGradPtr, XSIZE*YSIZE*sizeof(float));
float *weightGradCurvePtr = NULL;
cudaMalloc(&weightGradCurvePtr, XSIZE*YSIZE*sizeof(float));
float *biasGradCurvePtr = NULL;
cudaMalloc(&biasGradCurvePtr, XSIZE*YSIZE*sizeof(float));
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
FullyConnectedCurvatureKernel<<<gridBlock,threadBlock>>>(weightsGradPtr,biasGradPtr,shiftedWeightsPtr,shiftedBiasPtr,avgWeightGradPtr,avgBiasGradPtr,weightGradCurvePtr,biasGradCurvePtr,dropoutMaskPtr,prevLayerSize,thisLayerSize);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
FullyConnectedCurvatureKernel<<<gridBlock,threadBlock>>>(weightsGradPtr,biasGradPtr,shiftedWeightsPtr,shiftedBiasPtr,avgWeightGradPtr,avgBiasGradPtr,weightGradCurvePtr,biasGradCurvePtr,dropoutMaskPtr,prevLayerSize,thisLayerSize);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
FullyConnectedCurvatureKernel<<<gridBlock,threadBlock>>>(weightsGradPtr,biasGradPtr,shiftedWeightsPtr,shiftedBiasPtr,avgWeightGradPtr,avgBiasGradPtr,weightGradCurvePtr,biasGradCurvePtr,dropoutMaskPtr,prevLayerSize,thisLayerSize);
cudaDeviceSynchronize();
}
cudaFree(weightsGradPtr);
cudaFree(biasGradPtr);
cudaFree(shiftedWeightsPtr);
cudaFree(shiftedBiasPtr);
cudaFree(avgWeightGradPtr);
cudaFree(avgBiasGradPtr);
cudaFree(weightGradCurvePtr);
cudaFree(biasGradCurvePtr);
cudaFree(dropoutMaskPtr);
}