#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "__word2vecEvalNeg.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int nrows = 1;
int ncols = 1;
int *WA = NULL;
cudaMalloc(&WA, XSIZE*YSIZE*sizeof(int));
int *WB = NULL;
cudaMalloc(&WB, XSIZE*YSIZE*sizeof(int));
float *A = NULL;
cudaMalloc(&A, XSIZE*YSIZE*sizeof(float));
float *B = NULL;
cudaMalloc(&B, XSIZE*YSIZE*sizeof(float));
float *Retval = NULL;
cudaMalloc(&Retval, XSIZE*YSIZE*sizeof(float));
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
__word2vecEvalNeg<<<gridBlock,threadBlock>>>(nrows,ncols,WA,WB,A,B,Retval);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
__word2vecEvalNeg<<<gridBlock,threadBlock>>>(nrows,ncols,WA,WB,A,B,Retval);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
__word2vecEvalNeg<<<gridBlock,threadBlock>>>(nrows,ncols,WA,WB,A,B,Retval);
cudaDeviceSynchronize();
}
cudaFree(WA);
cudaFree(WB);
cudaFree(A);
cudaFree(B);
cudaFree(Retval);
}