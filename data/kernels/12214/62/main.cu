#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "exclscnmb2e.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *d_data0 = NULL;
cudaMalloc(&d_data0, XSIZE*YSIZE*sizeof(int));
int *d_output0 = NULL;
cudaMalloc(&d_output0, XSIZE*YSIZE*sizeof(int));
int *d_data1 = NULL;
cudaMalloc(&d_data1, XSIZE*YSIZE*sizeof(int));
int *d_output1 = NULL;
cudaMalloc(&d_output1, XSIZE*YSIZE*sizeof(int));
int *d_data2 = NULL;
cudaMalloc(&d_data2, XSIZE*YSIZE*sizeof(int));
int *d_output2 = NULL;
cudaMalloc(&d_output2, XSIZE*YSIZE*sizeof(int));
int *d_data3 = NULL;
cudaMalloc(&d_data3, XSIZE*YSIZE*sizeof(int));
int *d_output3 = NULL;
cudaMalloc(&d_output3, XSIZE*YSIZE*sizeof(int));
int *d_data4 = NULL;
cudaMalloc(&d_data4, XSIZE*YSIZE*sizeof(int));
int *d_output4 = NULL;
cudaMalloc(&d_output4, XSIZE*YSIZE*sizeof(int));
int *d_data5 = NULL;
cudaMalloc(&d_data5, XSIZE*YSIZE*sizeof(int));
int *d_output5 = NULL;
cudaMalloc(&d_output5, XSIZE*YSIZE*sizeof(int));
int *d_data6 = NULL;
cudaMalloc(&d_data6, XSIZE*YSIZE*sizeof(int));
int *d_output6 = NULL;
cudaMalloc(&d_output6, XSIZE*YSIZE*sizeof(int));
int *d_data7 = NULL;
cudaMalloc(&d_data7, XSIZE*YSIZE*sizeof(int));
int *d_output7 = NULL;
cudaMalloc(&d_output7, XSIZE*YSIZE*sizeof(int));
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
exclscnmb2e<<<gridBlock,threadBlock>>>(d_data0,d_output0,d_data1,d_output1,d_data2,d_output2,d_data3,d_output3,d_data4,d_output4,d_data5,d_output5,d_data6,d_output6,d_data7,d_output7);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
exclscnmb2e<<<gridBlock,threadBlock>>>(d_data0,d_output0,d_data1,d_output1,d_data2,d_output2,d_data3,d_output3,d_data4,d_output4,d_data5,d_output5,d_data6,d_output6,d_data7,d_output7);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
exclscnmb2e<<<gridBlock,threadBlock>>>(d_data0,d_output0,d_data1,d_output1,d_data2,d_output2,d_data3,d_output3,d_data4,d_output4,d_data5,d_output5,d_data6,d_output6,d_data7,d_output7);
cudaDeviceSynchronize();
}
cudaFree(d_data0);
cudaFree(d_output0);
cudaFree(d_data1);
cudaFree(d_output1);
cudaFree(d_data2);
cudaFree(d_output2);
cudaFree(d_data3);
cudaFree(d_output3);
cudaFree(d_data4);
cudaFree(d_output4);
cudaFree(d_data5);
cudaFree(d_output5);
cudaFree(d_data6);
cudaFree(d_output6);
cudaFree(d_data7);
cudaFree(d_output7);
}