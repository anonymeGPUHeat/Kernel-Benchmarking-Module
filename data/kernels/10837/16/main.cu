#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "refine_computeBestDepthSimMaps_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *osim = NULL;
cudaMalloc(&osim, XSIZE*YSIZE*sizeof(float));
int osim_p = 1;
float *odpt = NULL;
cudaMalloc(&odpt, XSIZE*YSIZE*sizeof(float));
int odpt_p = 1;
float3 *isims = NULL;
cudaMalloc(&isims, XSIZE*YSIZE*sizeof(float3));
int isims_p = 1;
float3 *idpts = NULL;
cudaMalloc(&idpts, XSIZE*YSIZE*sizeof(float3));
int idpts_p = 1;
int width = XSIZE;
int height = YSIZE;
float simThr = 1;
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
refine_computeBestDepthSimMaps_kernel<<<gridBlock,threadBlock>>>(osim,osim_p,odpt,odpt_p,isims,isims_p,idpts,idpts_p,width,height,simThr);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
refine_computeBestDepthSimMaps_kernel<<<gridBlock,threadBlock>>>(osim,osim_p,odpt,odpt_p,isims,isims_p,idpts,idpts_p,width,height,simThr);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
refine_computeBestDepthSimMaps_kernel<<<gridBlock,threadBlock>>>(osim,osim_p,odpt,odpt_p,isims,isims_p,idpts,idpts_p,width,height,simThr);
cudaDeviceSynchronize();
}
cudaFree(osim);
cudaFree(odpt);
cudaFree(isims);
cudaFree(idpts);
}