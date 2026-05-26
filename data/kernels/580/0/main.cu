#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "network_corr.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *templates = NULL;
cudaMalloc(&templates, XSIZE*YSIZE*sizeof(float));
float *sum_square_template = NULL;
cudaMalloc(&sum_square_template, XSIZE*YSIZE*sizeof(float));
int *moveout = NULL;
cudaMalloc(&moveout, XSIZE*YSIZE*sizeof(int));
float *data = NULL;
cudaMalloc(&data, XSIZE*YSIZE*sizeof(float));
float *weights = NULL;
cudaMalloc(&weights, XSIZE*YSIZE*sizeof(float));
size_t step = 1;
size_t n_samples_template = 1;
size_t n_samples_data = 1;
size_t n_stations = 1;
size_t n_components = 1;
int chunk_offset = 1;
int chunk_size = XSIZE*YSIZE;
float *cc_mat = NULL;
cudaMalloc(&cc_mat, XSIZE*YSIZE*sizeof(float));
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
network_corr<<<gridBlock,threadBlock>>>(templates,sum_square_template,moveout,data,weights,step,n_samples_template,n_samples_data,n_stations,n_components,chunk_offset,chunk_size,cc_mat);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
network_corr<<<gridBlock,threadBlock>>>(templates,sum_square_template,moveout,data,weights,step,n_samples_template,n_samples_data,n_stations,n_components,chunk_offset,chunk_size,cc_mat);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
network_corr<<<gridBlock,threadBlock>>>(templates,sum_square_template,moveout,data,weights,step,n_samples_template,n_samples_data,n_stations,n_components,chunk_offset,chunk_size,cc_mat);
cudaDeviceSynchronize();
}
cudaFree(templates);
cudaFree(sum_square_template);
cudaFree(moveout);
cudaFree(data);
cudaFree(weights);
cudaFree(cc_mat);
}