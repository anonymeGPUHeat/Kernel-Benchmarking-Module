#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "ccc_cmp_kernaldm.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float *data1 = NULL;
cudaMalloc(&data1, XSIZE*YSIZE*sizeof(const float));
const float *data2 = NULL;
cudaMalloc(&data2, XSIZE*YSIZE*sizeof(const float));
const float *dm = NULL;
cudaMalloc(&dm, XSIZE*YSIZE*sizeof(const float));
float *device_soln = NULL;
cudaMalloc(&device_soln, XSIZE*YSIZE*sizeof(float));
const int size = 1;
const int num_calcs = 1;
const int num_threads = 1;
const int offset = 1;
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
ccc_cmp_kernaldm<<<gridBlock,threadBlock>>>(data1,data2,dm,device_soln,size,num_calcs,num_threads,offset);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
ccc_cmp_kernaldm<<<gridBlock,threadBlock>>>(data1,data2,dm,device_soln,size,num_calcs,num_threads,offset);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
ccc_cmp_kernaldm<<<gridBlock,threadBlock>>>(data1,data2,dm,device_soln,size,num_calcs,num_threads,offset);
cudaDeviceSynchronize();
}
cudaFree(data1);
cudaFree(data2);
cudaFree(dm);
cudaFree(device_soln);
}