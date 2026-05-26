#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "update_potential_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *potential_acoustic = NULL;
cudaMalloc(&potential_acoustic, XSIZE*YSIZE*sizeof(float));
float *potential_dot_acoustic = NULL;
cudaMalloc(&potential_dot_acoustic, XSIZE*YSIZE*sizeof(float));
float *potential_dot_dot_acoustic = NULL;
cudaMalloc(&potential_dot_dot_acoustic, XSIZE*YSIZE*sizeof(float));
const int size = 1;
const float deltat = 1;
const float deltatsqover2 = 1;
const float deltatover2 = 1;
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
update_potential_kernel<<<gridBlock,threadBlock>>>(potential_acoustic,potential_dot_acoustic,potential_dot_dot_acoustic,size,deltat,deltatsqover2,deltatover2);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
update_potential_kernel<<<gridBlock,threadBlock>>>(potential_acoustic,potential_dot_acoustic,potential_dot_dot_acoustic,size,deltat,deltatsqover2,deltatover2);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
update_potential_kernel<<<gridBlock,threadBlock>>>(potential_acoustic,potential_dot_acoustic,potential_dot_dot_acoustic,size,deltat,deltatsqover2,deltatover2);
cudaDeviceSynchronize();
}
cudaFree(potential_acoustic);
cudaFree(potential_dot_acoustic);
cudaFree(potential_dot_dot_acoustic);
}