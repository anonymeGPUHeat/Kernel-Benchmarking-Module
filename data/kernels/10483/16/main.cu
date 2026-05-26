#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "forwardPathKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int noPaths = 1;
int nYears = 1;
int noSpecies = 1;
int noPatches = 1;
int noControls = 1;
int noUncertainties = 1;
float timeStep = 1;
float *initPops = NULL;
cudaMalloc(&initPops, XSIZE*YSIZE*sizeof(float));
float *pops = NULL;
cudaMalloc(&pops, XSIZE*YSIZE*sizeof(float));
float *mmm = NULL;
cudaMalloc(&mmm, XSIZE*YSIZE*sizeof(float));
int *rowIdx = NULL;
cudaMalloc(&rowIdx, XSIZE*YSIZE*sizeof(int));
int *elemsPerCol = NULL;
cudaMalloc(&elemsPerCol, XSIZE*YSIZE*sizeof(int));
int maxElems = 1;
float *speciesParams = NULL;
cudaMalloc(&speciesParams, XSIZE*YSIZE*sizeof(float));
float *caps = NULL;
cudaMalloc(&caps, XSIZE*YSIZE*sizeof(float));
float *aars = NULL;
cudaMalloc(&aars, XSIZE*YSIZE*sizeof(float));
float *uncertParams = NULL;
cudaMalloc(&uncertParams, XSIZE*YSIZE*sizeof(float));
int *controls = NULL;
cudaMalloc(&controls, XSIZE*YSIZE*sizeof(int));
float *uJumps = NULL;
cudaMalloc(&uJumps, XSIZE*YSIZE*sizeof(float));
float *uBrownian = NULL;
cudaMalloc(&uBrownian, XSIZE*YSIZE*sizeof(float));
float *uJumpSizes = NULL;
cudaMalloc(&uJumpSizes, XSIZE*YSIZE*sizeof(float));
float *uJumpsSpecies = NULL;
cudaMalloc(&uJumpsSpecies, XSIZE*YSIZE*sizeof(float));
float *uBrownianSpecies = NULL;
cudaMalloc(&uBrownianSpecies, XSIZE*YSIZE*sizeof(float));
float *uJumpSizesSpecies = NULL;
cudaMalloc(&uJumpSizesSpecies, XSIZE*YSIZE*sizeof(float));
float *rgr = NULL;
cudaMalloc(&rgr, XSIZE*YSIZE*sizeof(float));
float *uResults = NULL;
cudaMalloc(&uResults, XSIZE*YSIZE*sizeof(float));
float *totalPops = NULL;
cudaMalloc(&totalPops, XSIZE*YSIZE*sizeof(float));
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
forwardPathKernel<<<gridBlock,threadBlock>>>(noPaths,nYears,noSpecies,noPatches,noControls,noUncertainties,timeStep,initPops,pops,mmm,rowIdx,elemsPerCol,maxElems,speciesParams,caps,aars,uncertParams,controls,uJumps,uBrownian,uJumpSizes,uJumpsSpecies,uBrownianSpecies,uJumpSizesSpecies,rgr,uResults,totalPops);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
forwardPathKernel<<<gridBlock,threadBlock>>>(noPaths,nYears,noSpecies,noPatches,noControls,noUncertainties,timeStep,initPops,pops,mmm,rowIdx,elemsPerCol,maxElems,speciesParams,caps,aars,uncertParams,controls,uJumps,uBrownian,uJumpSizes,uJumpsSpecies,uBrownianSpecies,uJumpSizesSpecies,rgr,uResults,totalPops);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
forwardPathKernel<<<gridBlock,threadBlock>>>(noPaths,nYears,noSpecies,noPatches,noControls,noUncertainties,timeStep,initPops,pops,mmm,rowIdx,elemsPerCol,maxElems,speciesParams,caps,aars,uncertParams,controls,uJumps,uBrownian,uJumpSizes,uJumpsSpecies,uBrownianSpecies,uJumpSizesSpecies,rgr,uResults,totalPops);
cudaDeviceSynchronize();
}
cudaFree(initPops);
cudaFree(pops);
cudaFree(mmm);
cudaFree(rowIdx);
cudaFree(elemsPerCol);
cudaFree(speciesParams);
cudaFree(caps);
cudaFree(aars);
cudaFree(uncertParams);
cudaFree(controls);
cudaFree(uJumps);
cudaFree(uBrownian);
cudaFree(uJumpSizes);
cudaFree(uJumpsSpecies);
cudaFree(uBrownianSpecies);
cudaFree(uJumpSizesSpecies);
cudaFree(rgr);
cudaFree(uResults);
cudaFree(totalPops);
}