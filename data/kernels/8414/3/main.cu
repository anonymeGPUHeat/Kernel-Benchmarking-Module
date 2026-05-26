#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "calculate_sumterm_part.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double2 *Up = NULL;
cudaMalloc(&Up, XSIZE*YSIZE*sizeof(double2));
double2 *Vpl = NULL;
cudaMalloc(&Vpl, XSIZE*YSIZE*sizeof(double2));
const double2 *A_t = NULL;
cudaMalloc(&A_t, XSIZE*YSIZE*sizeof(const double2));
const double *SR = NULL;
cudaMalloc(&SR, XSIZE*YSIZE*sizeof(const double));
const unsigned char *nonzero_midx1234s = NULL;
cudaMalloc(&nonzero_midx1234s, XSIZE*YSIZE*sizeof(const unsigned char));
const unsigned int N = 1;
const unsigned int M = 1;
const double SK_factor = 1;
const unsigned int NUM_NONZERO = 1;
const unsigned int NUM_MODES = 1;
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
calculate_sumterm_part<<<gridBlock,threadBlock>>>(Up,Vpl,A_t,SR,nonzero_midx1234s,N,M,SK_factor,NUM_NONZERO,NUM_MODES);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
calculate_sumterm_part<<<gridBlock,threadBlock>>>(Up,Vpl,A_t,SR,nonzero_midx1234s,N,M,SK_factor,NUM_NONZERO,NUM_MODES);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
calculate_sumterm_part<<<gridBlock,threadBlock>>>(Up,Vpl,A_t,SR,nonzero_midx1234s,N,M,SK_factor,NUM_NONZERO,NUM_MODES);
cudaDeviceSynchronize();
}
cudaFree(Up);
cudaFree(Vpl);
cudaFree(A_t);
cudaFree(SR);
cudaFree(nonzero_midx1234s);
}