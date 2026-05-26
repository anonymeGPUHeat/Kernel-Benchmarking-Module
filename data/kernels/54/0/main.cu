#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "computeMI_Kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *MIs = NULL;
cudaMalloc(&MIs, XSIZE*YSIZE*sizeof(float));
uint8_t *input = NULL;
cudaMalloc(&input, XSIZE*YSIZE*sizeof(uint8_t));
int rowCount = 1;
int colCount = 1;
int *countNZ = NULL;
cudaMalloc(&countNZ, XSIZE*YSIZE*sizeof(int));
int offset = 2;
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
computeMI_Kernel<<<gridBlock,threadBlock>>>(MIs,input,rowCount,colCount,countNZ,offset);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
computeMI_Kernel<<<gridBlock,threadBlock>>>(MIs,input,rowCount,colCount,countNZ,offset);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
computeMI_Kernel<<<gridBlock,threadBlock>>>(MIs,input,rowCount,colCount,countNZ,offset);
cudaDeviceSynchronize();
}
cudaFree(MIs);
cudaFree(input);
cudaFree(countNZ);
}