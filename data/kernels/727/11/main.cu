#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "update_synaptic_efficacies_or_weights_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_recent_presynaptic_activities_C = NULL;
cudaMalloc(&d_recent_presynaptic_activities_C, XSIZE*YSIZE*sizeof(float));
float *d_recent_postsynaptic_activities_D = NULL;
cudaMalloc(&d_recent_postsynaptic_activities_D, XSIZE*YSIZE*sizeof(float));
int *d_postsynaptic_neuron_indices = NULL;
cudaMalloc(&d_postsynaptic_neuron_indices, XSIZE*YSIZE*sizeof(int));
float *d_synaptic_efficacies_or_weights = NULL;
cudaMalloc(&d_synaptic_efficacies_or_weights, XSIZE*YSIZE*sizeof(float));
float current_time_in_seconds = 1;
float *d_time_of_last_spike_to_reach_synapse = NULL;
cudaMalloc(&d_time_of_last_spike_to_reach_synapse, XSIZE*YSIZE*sizeof(float));
float *d_last_spike_time_of_each_neuron = NULL;
cudaMalloc(&d_last_spike_time_of_each_neuron, XSIZE*YSIZE*sizeof(float));
float learning_rate_rho = 1;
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
update_synaptic_efficacies_or_weights_kernel<<<gridBlock,threadBlock>>>(d_recent_presynaptic_activities_C,d_recent_postsynaptic_activities_D,d_postsynaptic_neuron_indices,d_synaptic_efficacies_or_weights,current_time_in_seconds,d_time_of_last_spike_to_reach_synapse,d_last_spike_time_of_each_neuron,learning_rate_rho,d_plastic_synapse_indices,total_number_of_plastic_synapses);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
update_synaptic_efficacies_or_weights_kernel<<<gridBlock,threadBlock>>>(d_recent_presynaptic_activities_C,d_recent_postsynaptic_activities_D,d_postsynaptic_neuron_indices,d_synaptic_efficacies_or_weights,current_time_in_seconds,d_time_of_last_spike_to_reach_synapse,d_last_spike_time_of_each_neuron,learning_rate_rho,d_plastic_synapse_indices,total_number_of_plastic_synapses);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
update_synaptic_efficacies_or_weights_kernel<<<gridBlock,threadBlock>>>(d_recent_presynaptic_activities_C,d_recent_postsynaptic_activities_D,d_postsynaptic_neuron_indices,d_synaptic_efficacies_or_weights,current_time_in_seconds,d_time_of_last_spike_to_reach_synapse,d_last_spike_time_of_each_neuron,learning_rate_rho,d_plastic_synapse_indices,total_number_of_plastic_synapses);
cudaDeviceSynchronize();
}
cudaFree(d_recent_presynaptic_activities_C);
cudaFree(d_recent_postsynaptic_activities_D);
cudaFree(d_postsynaptic_neuron_indices);
cudaFree(d_synaptic_efficacies_or_weights);
cudaFree(d_time_of_last_spike_to_reach_synapse);
cudaFree(d_last_spike_time_of_each_neuron);
cudaFree(d_plastic_synapse_indices);
}