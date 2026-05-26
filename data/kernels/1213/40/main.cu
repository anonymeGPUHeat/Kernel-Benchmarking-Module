#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "decat.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *output1 = NULL;
cudaMalloc(&output1, XSIZE*YSIZE*sizeof(float));
float *output2 = NULL;
cudaMalloc(&output2, XSIZE*YSIZE*sizeof(float));
float *output3 = NULL;
cudaMalloc(&output3, XSIZE*YSIZE*sizeof(float));
float *output4 = NULL;
cudaMalloc(&output4, XSIZE*YSIZE*sizeof(float));
size_t num1 = 1;
size_t num2 = 1;
size_t num3 = 1;
size_t num4 = 1;
size_t maxNum = 1;
float *input = NULL;
cudaMalloc(&input, XSIZE*YSIZE*sizeof(float));
const int numPerBatch = 1;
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
decat<<<gridBlock,threadBlock>>>(output1,output2,output3,output4,num1,num2,num3,num4,maxNum,input,numPerBatch);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
decat<<<gridBlock,threadBlock>>>(output1,output2,output3,output4,num1,num2,num3,num4,maxNum,input,numPerBatch);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
decat<<<gridBlock,threadBlock>>>(output1,output2,output3,output4,num1,num2,num3,num4,maxNum,input,numPerBatch);
cudaDeviceSynchronize();
}
cudaFree(output1);
cudaFree(output2);
cudaFree(output3);
cudaFree(output4);
cudaFree(input);
}