#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "cuda_neural_net.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *Weights_D = NULL;
cudaMalloc(&Weights_D, XSIZE*YSIZE*sizeof(float));
int num_per_sweeper = 1;
int num_per_layer = 1;
int num_per_input = 1;
int num_per_output = 1;
int num_weights = 1;
int num_layers = 1;
float response = 1;
float *inputs_d = NULL;
cudaMalloc(&inputs_d, XSIZE*YSIZE*sizeof(float));
float *outputs_d = NULL;
cudaMalloc(&outputs_d, XSIZE*YSIZE*sizeof(float));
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
cuda_neural_net<<<gridBlock,threadBlock>>>(Weights_D,num_per_sweeper,num_per_layer,num_per_input,num_per_output,num_weights,num_layers,response,inputs_d,outputs_d);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
cuda_neural_net<<<gridBlock,threadBlock>>>(Weights_D,num_per_sweeper,num_per_layer,num_per_input,num_per_output,num_weights,num_layers,response,inputs_d,outputs_d);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
cuda_neural_net<<<gridBlock,threadBlock>>>(Weights_D,num_per_sweeper,num_per_layer,num_per_input,num_per_output,num_weights,num_layers,response,inputs_d,outputs_d);
cudaDeviceSynchronize();
}
cudaFree(Weights_D);
cudaFree(inputs_d);
cudaFree(outputs_d);
}