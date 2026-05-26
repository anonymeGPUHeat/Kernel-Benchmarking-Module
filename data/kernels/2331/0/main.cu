#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "histDupeKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024},{2,512},{4,256},{8,128},{16,64},{32,32},{64,16},{128,8},{256,4},{4,128},{8,64},{1024,1},{512,2}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p; int matrix_start = (argc > 1) ? strtol(argv[1], &p, 10) : 0;
int matrix_end = (argc > 2) ? strtol(argv[2], &p, 10) : 7;
for(int matrix_idx=matrix_start; matrix_idx<matrix_end; matrix_idx++){
for(int block_idx=0; block_idx<13; block_idx++){
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *data1 = NULL;
cudaMalloc(&data1, XSIZE*YSIZE*sizeof(float));
float *data2 = NULL;
cudaMalloc(&data2, XSIZE*YSIZE*sizeof(float));
float *confidence1 = NULL;
cudaMalloc(&confidence1, XSIZE*YSIZE*sizeof(float));
float *confidence2 = NULL;
cudaMalloc(&confidence2, XSIZE*YSIZE*sizeof(float));
int *ids1 = NULL;
cudaMalloc(&ids1, XSIZE*YSIZE*sizeof(int));
int *ids2 = NULL;
cudaMalloc(&ids2, XSIZE*YSIZE*sizeof(int));
int *results_id1 = NULL;
cudaMalloc(&results_id1, XSIZE*YSIZE*sizeof(int));
int *results_id2 = NULL;
cudaMalloc(&results_id2, XSIZE*YSIZE*sizeof(int));
float *results_similarity = NULL;
cudaMalloc(&results_similarity, XSIZE*YSIZE*sizeof(float));
int *result_count = NULL;
cudaMalloc(&result_count, XSIZE*YSIZE*sizeof(int));
int N1 = 1;
int N2 = 1;
int max_results = 1;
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
histDupeKernel<<<gridBlock,threadBlock>>>(data1,data2,confidence1,confidence2,ids1,ids2,results_id1,results_id2,results_similarity,result_count,N1,N2,max_results);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
histDupeKernel<<<gridBlock,threadBlock>>>(data1,data2,confidence1,confidence2,ids1,ids2,results_id1,results_id2,results_similarity,result_count,N1,N2,max_results);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
histDupeKernel<<<gridBlock,threadBlock>>>(data1,data2,confidence1,confidence2,ids1,ids2,results_id1,results_id2,results_similarity,result_count,N1,N2,max_results);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(data1);
cudaFree(data2);
cudaFree(confidence1);
cudaFree(confidence2);
cudaFree(ids1);
cudaFree(ids2);
cudaFree(results_id1);
cudaFree(results_id2);
cudaFree(results_similarity);
cudaFree(result_count);
}
}
}