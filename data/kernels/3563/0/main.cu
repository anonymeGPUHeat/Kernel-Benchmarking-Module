#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "graph_determ_weights.cu"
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
unsigned int *contact_mat_cum_row_indexes = NULL;
cudaMalloc(&contact_mat_cum_row_indexes, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *contact_mat_column_indexes = NULL;
cudaMalloc(&contact_mat_column_indexes, XSIZE*YSIZE*sizeof(unsigned int));
float *contact_mat_values = NULL;
cudaMalloc(&contact_mat_values, XSIZE*YSIZE*sizeof(float));
unsigned int rows = 1;
unsigned int values = 1;
float *immunities = NULL;
cudaMalloc(&immunities, XSIZE*YSIZE*sizeof(float));
float *shedding_curve = NULL;
cudaMalloc(&shedding_curve, XSIZE*YSIZE*sizeof(float));
unsigned int infection_length = 1;
float transmission_rate = 1;
int *infection_mat_values = NULL;
cudaMalloc(&infection_mat_values, XSIZE*YSIZE*sizeof(int));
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
graph_determ_weights<<<gridBlock,threadBlock>>>(contact_mat_cum_row_indexes,contact_mat_column_indexes,contact_mat_values,rows,values,immunities,shedding_curve,infection_length,transmission_rate,infection_mat_values);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
graph_determ_weights<<<gridBlock,threadBlock>>>(contact_mat_cum_row_indexes,contact_mat_column_indexes,contact_mat_values,rows,values,immunities,shedding_curve,infection_length,transmission_rate,infection_mat_values);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
graph_determ_weights<<<gridBlock,threadBlock>>>(contact_mat_cum_row_indexes,contact_mat_column_indexes,contact_mat_values,rows,values,immunities,shedding_curve,infection_length,transmission_rate,infection_mat_values);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(contact_mat_cum_row_indexes);
cudaFree(contact_mat_column_indexes);
cudaFree(contact_mat_values);
cudaFree(immunities);
cudaFree(shedding_curve);
cudaFree(infection_mat_values);
}
}
}