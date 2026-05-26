#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "weight_division_calc.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *sum_squared_afferent_values = NULL;
cudaMalloc(&sum_squared_afferent_values, XSIZE*YSIZE*sizeof(float));
float *afferent_weight_change_updater = NULL;
cudaMalloc(&afferent_weight_change_updater, XSIZE*YSIZE*sizeof(float));
float *weight_divisor = NULL;
cudaMalloc(&weight_divisor, XSIZE*YSIZE*sizeof(float));
bool *neuron_in_plasticity_set = NULL;
cudaMalloc(&neuron_in_plasticity_set, XSIZE*YSIZE*sizeof(bool));
size_t total_number_of_neurons = 1;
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
weight_division_calc<<<gridBlock,threadBlock>>>(sum_squared_afferent_values,afferent_weight_change_updater,weight_divisor,neuron_in_plasticity_set,total_number_of_neurons);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
weight_division_calc<<<gridBlock,threadBlock>>>(sum_squared_afferent_values,afferent_weight_change_updater,weight_divisor,neuron_in_plasticity_set,total_number_of_neurons);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
weight_division_calc<<<gridBlock,threadBlock>>>(sum_squared_afferent_values,afferent_weight_change_updater,weight_divisor,neuron_in_plasticity_set,total_number_of_neurons);
cudaDeviceSynchronize();
}
cudaFree(sum_squared_afferent_values);
cudaFree(afferent_weight_change_updater);
cudaFree(weight_divisor);
cudaFree(neuron_in_plasticity_set);
}