#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "calculateFitness.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *classIds = NULL;
cudaMalloc(&classIds, XSIZE*YSIZE*sizeof(int));
int *roomIds = NULL;
cudaMalloc(&roomIds, XSIZE*YSIZE*sizeof(int));
int *roomCapacities = NULL;
cudaMalloc(&roomCapacities, XSIZE*YSIZE*sizeof(int));
int *groupIds = NULL;
cudaMalloc(&groupIds, XSIZE*YSIZE*sizeof(int));
int *groupSizes = NULL;
cudaMalloc(&groupSizes, XSIZE*YSIZE*sizeof(int));
int *timeSlotIds = NULL;
cudaMalloc(&timeSlotIds, XSIZE*YSIZE*sizeof(int));
int *profIds = NULL;
cudaMalloc(&profIds, XSIZE*YSIZE*sizeof(int));
int *clashes = NULL;
cudaMalloc(&clashes, XSIZE*YSIZE*sizeof(int));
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
calculateFitness<<<gridBlock,threadBlock>>>(classIds,roomIds,roomCapacities,groupIds,groupSizes,timeSlotIds,profIds,clashes);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
calculateFitness<<<gridBlock,threadBlock>>>(classIds,roomIds,roomCapacities,groupIds,groupSizes,timeSlotIds,profIds,clashes);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
calculateFitness<<<gridBlock,threadBlock>>>(classIds,roomIds,roomCapacities,groupIds,groupSizes,timeSlotIds,profIds,clashes);
cudaDeviceSynchronize();
}
cudaFree(classIds);
cudaFree(roomIds);
cudaFree(roomCapacities);
cudaFree(groupIds);
cudaFree(groupSizes);
cudaFree(timeSlotIds);
cudaFree(profIds);
cudaFree(clashes);
}