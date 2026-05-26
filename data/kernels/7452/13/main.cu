#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "rgb2binaryKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
unsigned char *imgr = NULL;
cudaMalloc(&imgr, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *imgg = NULL;
cudaMalloc(&imgg, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *imgb = NULL;
cudaMalloc(&imgb, XSIZE*YSIZE*sizeof(unsigned char));
unsigned char *img_binary = NULL;
cudaMalloc(&img_binary, XSIZE*YSIZE*sizeof(unsigned char));
int n = XSIZE*YSIZE;
int umbral = 1;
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
rgb2binaryKernel<<<gridBlock,threadBlock>>>(imgr,imgg,imgb,img_binary,n,umbral);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
rgb2binaryKernel<<<gridBlock,threadBlock>>>(imgr,imgg,imgb,img_binary,n,umbral);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
rgb2binaryKernel<<<gridBlock,threadBlock>>>(imgr,imgg,imgb,img_binary,n,umbral);
cudaDeviceSynchronize();
}
cudaFree(imgr);
cudaFree(imgg);
cudaFree(imgb);
cudaFree(img_binary);
}