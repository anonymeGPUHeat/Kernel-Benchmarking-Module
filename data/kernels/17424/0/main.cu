#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "mvm_gpu.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[9][2] = {{1,1024},{4,256},{8,128},{16,64},{32,32},{4,128},{8,64},{1024,1},{512,2}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p; int matrix_start = (argc > 1) ? strtol(argv[1], &p, 10) : 0;
int matrix_end = (argc > 2) ? strtol(argv[2], &p, 10) : 7;
for(int matrix_idx=matrix_start; matrix_idx<matrix_end; matrix_idx++){
for(int block_idx=0; block_idx<9; block_idx++){
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *A_cuda = NULL;
cudaMalloc(&A_cuda, XSIZE*YSIZE*sizeof(double));
double *X_cuda = NULL;
cudaMalloc(&X_cuda, XSIZE*YSIZE*sizeof(double));
double *Y_cuda = NULL;
cudaMalloc(&Y_cuda, XSIZE*YSIZE*sizeof(double));
int *m_locals_cuda = NULL;
cudaMalloc(&m_locals_cuda, XSIZE*YSIZE*sizeof(int));
int *A_all_pos_cuda = NULL;
cudaMalloc(&A_all_pos_cuda, XSIZE*YSIZE*sizeof(int));
int n = XSIZE*YSIZE;
int nthreads = 1;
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
cudaError_t err;
cudaFree(0);
mvm_gpu<<<gridBlock,threadBlock>>>(A_cuda,X_cuda,Y_cuda,m_locals_cuda,A_all_pos_cuda,n,nthreads);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
mvm_gpu<<<gridBlock,threadBlock>>>(A_cuda,X_cuda,Y_cuda,m_locals_cuda,A_all_pos_cuda,n,nthreads);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
mvm_gpu<<<gridBlock,threadBlock>>>(A_cuda,X_cuda,Y_cuda,m_locals_cuda,A_all_pos_cuda,n,nthreads);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(A_cuda);
cudaFree(X_cuda);
cudaFree(Y_cuda);
cudaFree(m_locals_cuda);
cudaFree(A_all_pos_cuda);
}
}
}