#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "computePathStates.cu"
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
int noDims = 1;
int nYears = 1;
int noControls = 1;
int year = 1;
float unitCost = 1;
float unitRevenue = 1;
int *controls = NULL;
cudaMalloc(&controls, XSIZE*YSIZE*sizeof(int));
int noFuels = 1;
float *fuelCosts = NULL;
cudaMalloc(&fuelCosts, XSIZE*YSIZE*sizeof(float));
float *uResults = NULL;
cudaMalloc(&uResults, XSIZE*YSIZE*sizeof(float));
float *uComposition = NULL;
cudaMalloc(&uComposition, XSIZE*YSIZE*sizeof(float));
int noUncertainties = 1;
int *fuelIdx = NULL;
cudaMalloc(&fuelIdx, XSIZE*YSIZE*sizeof(int));
int noCommodities = 1;
float *aars = NULL;
cudaMalloc(&aars, XSIZE*YSIZE*sizeof(float));
float *totalPops = NULL;
cudaMalloc(&totalPops, XSIZE*YSIZE*sizeof(float));
float *xin = NULL;
cudaMalloc(&xin, XSIZE*YSIZE*sizeof(float));
int *currControls = NULL;
cudaMalloc(&currControls, XSIZE*YSIZE*sizeof(int));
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
computePathStates<<<gridBlock,threadBlock>>>(noPaths,noDims,nYears,noControls,year,unitCost,unitRevenue,controls,noFuels,fuelCosts,uResults,uComposition,noUncertainties,fuelIdx,noCommodities,aars,totalPops,xin,currControls);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
computePathStates<<<gridBlock,threadBlock>>>(noPaths,noDims,nYears,noControls,year,unitCost,unitRevenue,controls,noFuels,fuelCosts,uResults,uComposition,noUncertainties,fuelIdx,noCommodities,aars,totalPops,xin,currControls);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
computePathStates<<<gridBlock,threadBlock>>>(noPaths,noDims,nYears,noControls,year,unitCost,unitRevenue,controls,noFuels,fuelCosts,uResults,uComposition,noUncertainties,fuelIdx,noCommodities,aars,totalPops,xin,currControls);
cudaDeviceSynchronize();
}
cudaFree(controls);
cudaFree(fuelCosts);
cudaFree(uResults);
cudaFree(uComposition);
cudaFree(fuelIdx);
cudaFree(aars);
cudaFree(totalPops);
cudaFree(xin);
cudaFree(currControls);
}