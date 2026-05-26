#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "back.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *h_out_d = NULL;
cudaMalloc(&h_out_d, XSIZE*YSIZE*sizeof(double));
double *weights_out_d = NULL;
cudaMalloc(&weights_out_d, XSIZE*YSIZE*sizeof(double));
double *weights_h_d = NULL;
cudaMalloc(&weights_h_d, XSIZE*YSIZE*sizeof(double));
double *weights_in_d = NULL;
cudaMalloc(&weights_in_d, XSIZE*YSIZE*sizeof(double));
double *outputs_d = NULL;
cudaMalloc(&outputs_d, XSIZE*YSIZE*sizeof(double));
double *deltas_h_d = NULL;
cudaMalloc(&deltas_h_d, XSIZE*YSIZE*sizeof(double));
double *deltas_h_new_d = NULL;
cudaMalloc(&deltas_h_new_d, XSIZE*YSIZE*sizeof(double));
double *deltas_o_d = NULL;
cudaMalloc(&deltas_o_d, XSIZE*YSIZE*sizeof(double));
double *weights_in_delta_d = NULL;
cudaMalloc(&weights_in_delta_d, XSIZE*YSIZE*sizeof(double));
double *weights_out_delta_d = NULL;
cudaMalloc(&weights_out_delta_d, XSIZE*YSIZE*sizeof(double));
double *weights_h_delta_d = NULL;
cudaMalloc(&weights_h_delta_d, XSIZE*YSIZE*sizeof(double));
int height = YSIZE;
int inputs = 1;
int outputs = 1;
int layers = 1;
double *training_in_d = NULL;
cudaMalloc(&training_in_d, XSIZE*YSIZE*sizeof(double));
double *training_out_d = NULL;
cudaMalloc(&training_out_d, XSIZE*YSIZE*sizeof(double));
int sample = 1;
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
back<<<gridBlock,threadBlock>>>(h_out_d,weights_out_d,weights_h_d,weights_in_d,outputs_d,deltas_h_d,deltas_h_new_d,deltas_o_d,weights_in_delta_d,weights_out_delta_d,weights_h_delta_d,height,inputs,outputs,layers,training_in_d,training_out_d,sample);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
back<<<gridBlock,threadBlock>>>(h_out_d,weights_out_d,weights_h_d,weights_in_d,outputs_d,deltas_h_d,deltas_h_new_d,deltas_o_d,weights_in_delta_d,weights_out_delta_d,weights_h_delta_d,height,inputs,outputs,layers,training_in_d,training_out_d,sample);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
back<<<gridBlock,threadBlock>>>(h_out_d,weights_out_d,weights_h_d,weights_in_d,outputs_d,deltas_h_d,deltas_h_new_d,deltas_o_d,weights_in_delta_d,weights_out_delta_d,weights_h_delta_d,height,inputs,outputs,layers,training_in_d,training_out_d,sample);
cudaDeviceSynchronize();
}
cudaFree(h_out_d);
cudaFree(weights_out_d);
cudaFree(weights_h_d);
cudaFree(weights_in_d);
cudaFree(outputs_d);
cudaFree(deltas_h_d);
cudaFree(deltas_h_new_d);
cudaFree(deltas_o_d);
cudaFree(weights_in_delta_d);
cudaFree(weights_out_delta_d);
cudaFree(weights_h_delta_d);
cudaFree(training_in_d);
cudaFree(training_out_d);
}