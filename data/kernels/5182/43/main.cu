#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "LSTMDeltaKernelBPTT.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *deltas = NULL;
cudaMalloc(&deltas, XSIZE*YSIZE*sizeof(float));
float *cellStates = NULL;
cudaMalloc(&cellStates, XSIZE*YSIZE*sizeof(float));
float *previousCellStates = NULL;
cudaMalloc(&previousCellStates, XSIZE*YSIZE*sizeof(float));
float *cellStateErrors = NULL;
cudaMalloc(&cellStateErrors, XSIZE*YSIZE*sizeof(float));
float *nextCellStateErrors = NULL;
cudaMalloc(&nextCellStateErrors, XSIZE*YSIZE*sizeof(float));
float *outputGateDeltas = NULL;
cudaMalloc(&outputGateDeltas, XSIZE*YSIZE*sizeof(float));
float *forgetGateDeltas = NULL;
cudaMalloc(&forgetGateDeltas, XSIZE*YSIZE*sizeof(float));
float *nextForgetGateDeltas = NULL;
cudaMalloc(&nextForgetGateDeltas, XSIZE*YSIZE*sizeof(float));
float *inputGateDeltas = NULL;
cudaMalloc(&inputGateDeltas, XSIZE*YSIZE*sizeof(float));
float *nextInputGateDeltas = NULL;
cudaMalloc(&nextInputGateDeltas, XSIZE*YSIZE*sizeof(float));
float *cellInputDeltas = NULL;
cudaMalloc(&cellInputDeltas, XSIZE*YSIZE*sizeof(float));
float *cellInputActivations = NULL;
cudaMalloc(&cellInputActivations, XSIZE*YSIZE*sizeof(float));
float *cellStateActivations = NULL;
cudaMalloc(&cellStateActivations, XSIZE*YSIZE*sizeof(float));
float *outputGateActivations = NULL;
cudaMalloc(&outputGateActivations, XSIZE*YSIZE*sizeof(float));
float *nextForgetGateActivations = NULL;
cudaMalloc(&nextForgetGateActivations, XSIZE*YSIZE*sizeof(float));
float *inputGateActivations = NULL;
cudaMalloc(&inputGateActivations, XSIZE*YSIZE*sizeof(float));
float *cellInputActivationDerivatives = NULL;
cudaMalloc(&cellInputActivationDerivatives, XSIZE*YSIZE*sizeof(float));
float *cellStateActivationDerivatives = NULL;
cudaMalloc(&cellStateActivationDerivatives, XSIZE*YSIZE*sizeof(float));
float *outputGateActivationDerivatives = NULL;
cudaMalloc(&outputGateActivationDerivatives, XSIZE*YSIZE*sizeof(float));
float *forgetGateActivationDerivatives = NULL;
cudaMalloc(&forgetGateActivationDerivatives, XSIZE*YSIZE*sizeof(float));
float *inputGateActivationDerivatives = NULL;
cudaMalloc(&inputGateActivationDerivatives, XSIZE*YSIZE*sizeof(float));
float *cellInputWeights = NULL;
cudaMalloc(&cellInputWeights, XSIZE*YSIZE*sizeof(float));
float *outputGateWeights = NULL;
cudaMalloc(&outputGateWeights, XSIZE*YSIZE*sizeof(float));
float *forgetGateWeights = NULL;
cudaMalloc(&forgetGateWeights, XSIZE*YSIZE*sizeof(float));
float *inputGateWeights = NULL;
cudaMalloc(&inputGateWeights, XSIZE*YSIZE*sizeof(float));
int inputCount = 1;
int cellCount = 1;
int cellsPerBlock = 1;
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
LSTMDeltaKernelBPTT<<<gridBlock,threadBlock>>>(deltas,cellStates,previousCellStates,cellStateErrors,nextCellStateErrors,outputGateDeltas,forgetGateDeltas,nextForgetGateDeltas,inputGateDeltas,nextInputGateDeltas,cellInputDeltas,cellInputActivations,cellStateActivations,outputGateActivations,nextForgetGateActivations,inputGateActivations,cellInputActivationDerivatives,cellStateActivationDerivatives,outputGateActivationDerivatives,forgetGateActivationDerivatives,inputGateActivationDerivatives,cellInputWeights,outputGateWeights,forgetGateWeights,inputGateWeights,inputCount,cellCount,cellsPerBlock);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
LSTMDeltaKernelBPTT<<<gridBlock,threadBlock>>>(deltas,cellStates,previousCellStates,cellStateErrors,nextCellStateErrors,outputGateDeltas,forgetGateDeltas,nextForgetGateDeltas,inputGateDeltas,nextInputGateDeltas,cellInputDeltas,cellInputActivations,cellStateActivations,outputGateActivations,nextForgetGateActivations,inputGateActivations,cellInputActivationDerivatives,cellStateActivationDerivatives,outputGateActivationDerivatives,forgetGateActivationDerivatives,inputGateActivationDerivatives,cellInputWeights,outputGateWeights,forgetGateWeights,inputGateWeights,inputCount,cellCount,cellsPerBlock);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
LSTMDeltaKernelBPTT<<<gridBlock,threadBlock>>>(deltas,cellStates,previousCellStates,cellStateErrors,nextCellStateErrors,outputGateDeltas,forgetGateDeltas,nextForgetGateDeltas,inputGateDeltas,nextInputGateDeltas,cellInputDeltas,cellInputActivations,cellStateActivations,outputGateActivations,nextForgetGateActivations,inputGateActivations,cellInputActivationDerivatives,cellStateActivationDerivatives,outputGateActivationDerivatives,forgetGateActivationDerivatives,inputGateActivationDerivatives,cellInputWeights,outputGateWeights,forgetGateWeights,inputGateWeights,inputCount,cellCount,cellsPerBlock);
cudaDeviceSynchronize();
}
cudaFree(deltas);
cudaFree(cellStates);
cudaFree(previousCellStates);
cudaFree(cellStateErrors);
cudaFree(nextCellStateErrors);
cudaFree(outputGateDeltas);
cudaFree(forgetGateDeltas);
cudaFree(nextForgetGateDeltas);
cudaFree(inputGateDeltas);
cudaFree(nextInputGateDeltas);
cudaFree(cellInputDeltas);
cudaFree(cellInputActivations);
cudaFree(cellStateActivations);
cudaFree(outputGateActivations);
cudaFree(nextForgetGateActivations);
cudaFree(inputGateActivations);
cudaFree(cellInputActivationDerivatives);
cudaFree(cellStateActivationDerivatives);
cudaFree(outputGateActivationDerivatives);
cudaFree(forgetGateActivationDerivatives);
cudaFree(inputGateActivationDerivatives);
cudaFree(cellInputWeights);
cudaFree(outputGateWeights);
cudaFree(forgetGateWeights);
cudaFree(inputGateWeights);
}