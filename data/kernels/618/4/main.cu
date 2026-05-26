#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_computeDesctriptorCUDARot.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
bool *_d_isdescriptor = NULL;
cudaMalloc(&_d_isdescriptor, XSIZE*YSIZE*sizeof(bool));
char *_d_vdescriptor = NULL;
cudaMalloc(&_d_vdescriptor, XSIZE*YSIZE*sizeof(char));
int *_d_keypointsIndexX = NULL;
cudaMalloc(&_d_keypointsIndexX, XSIZE*YSIZE*sizeof(int));
int *_d_keypointsIndexY = NULL;
cudaMalloc(&_d_keypointsIndexY, XSIZE*YSIZE*sizeof(int));
int *_d_keypointsRotation = NULL;
cudaMalloc(&_d_keypointsRotation, XSIZE*YSIZE*sizeof(int));
int _amountofkeypoints = 1;
unsigned int *_d_integralImage = NULL;
cudaMalloc(&_d_integralImage, XSIZE*YSIZE*sizeof(unsigned int));
int _d_width = XSIZE;
int _d_height = YSIZE;
float _scale = 2;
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
kernel_computeDesctriptorCUDARot<<<gridBlock,threadBlock>>>(_d_isdescriptor,_d_vdescriptor,_d_keypointsIndexX,_d_keypointsIndexY,_d_keypointsRotation,_amountofkeypoints,_d_integralImage,_d_width,_d_height,_scale);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_computeDesctriptorCUDARot<<<gridBlock,threadBlock>>>(_d_isdescriptor,_d_vdescriptor,_d_keypointsIndexX,_d_keypointsIndexY,_d_keypointsRotation,_amountofkeypoints,_d_integralImage,_d_width,_d_height,_scale);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_computeDesctriptorCUDARot<<<gridBlock,threadBlock>>>(_d_isdescriptor,_d_vdescriptor,_d_keypointsIndexX,_d_keypointsIndexY,_d_keypointsRotation,_amountofkeypoints,_d_integralImage,_d_width,_d_height,_scale);
cudaDeviceSynchronize();
}
cudaFree(_d_isdescriptor);
cudaFree(_d_vdescriptor);
cudaFree(_d_keypointsIndexX);
cudaFree(_d_keypointsIndexY);
cudaFree(_d_keypointsRotation);
cudaFree(_d_integralImage);
}