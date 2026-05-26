#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "__minkowskidist.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *A = NULL;
cudaMalloc(&A, XSIZE*YSIZE*sizeof(double));
int lda = 1;
double *B = NULL;
cudaMalloc(&B, XSIZE*YSIZE*sizeof(double));
int ldb = 1;
double *C = NULL;
cudaMalloc(&C, XSIZE*YSIZE*sizeof(double));
int ldc = 1;
int d = 1;
int nrows = 1;
int ncols = 1;
double p = 1;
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
__minkowskidist<<<gridBlock,threadBlock>>>(A,lda,B,ldb,C,ldc,d,nrows,ncols,p);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
__minkowskidist<<<gridBlock,threadBlock>>>(A,lda,B,ldb,C,ldc,d,nrows,ncols,p);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
__minkowskidist<<<gridBlock,threadBlock>>>(A,lda,B,ldb,C,ldc,d,nrows,ncols,p);
cudaDeviceSynchronize();
}
cudaFree(A);
cudaFree(B);
cudaFree(C);
}