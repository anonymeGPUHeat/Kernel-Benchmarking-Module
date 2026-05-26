#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "weight_update.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *postsyn_neuron = NULL;
cudaMalloc(&postsyn_neuron, XSIZE*YSIZE*sizeof(int));
bool *neuron_in_plasticity_set = NULL;
cudaMalloc(&neuron_in_plasticity_set, XSIZE*YSIZE*sizeof(bool));
float *current_weight = NULL;
cudaMalloc(&current_weight, XSIZE*YSIZE*sizeof(float));
float *weight_divisor = NULL;
cudaMalloc(&weight_divisor, XSIZE*YSIZE*sizeof(float));
int *d_plastic_synapse_indices = NULL;
cudaMalloc(&d_plastic_synapse_indices, XSIZE*YSIZE*sizeof(int));
size_t total_number_of_plastic_synapses = 1;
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
weight_update<<<gridBlock,threadBlock>>>(postsyn_neuron,neuron_in_plasticity_set,current_weight,weight_divisor,d_plastic_synapse_indices,total_number_of_plastic_synapses);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
weight_update<<<gridBlock,threadBlock>>>(postsyn_neuron,neuron_in_plasticity_set,current_weight,weight_divisor,d_plastic_synapse_indices,total_number_of_plastic_synapses);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
weight_update<<<gridBlock,threadBlock>>>(postsyn_neuron,neuron_in_plasticity_set,current_weight,weight_divisor,d_plastic_synapse_indices,total_number_of_plastic_synapses);
cudaDeviceSynchronize();
}
cudaFree(postsyn_neuron);
cudaFree(neuron_in_plasticity_set);
cudaFree(current_weight);
cudaFree(weight_divisor);
cudaFree(d_plastic_synapse_indices);
}