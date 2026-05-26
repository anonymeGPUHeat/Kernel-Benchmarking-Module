#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "izhikevich_update_membrane_potentials_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *d_membrane_potentials_v = NULL;
cudaMalloc(&d_membrane_potentials_v, XSIZE*YSIZE*sizeof(float));
float *d_states_u = NULL;
cudaMalloc(&d_states_u, XSIZE*YSIZE*sizeof(float));
float *d_param_a = NULL;
cudaMalloc(&d_param_a, XSIZE*YSIZE*sizeof(float));
float *d_param_b = NULL;
cudaMalloc(&d_param_b, XSIZE*YSIZE*sizeof(float));
float *d_current_injections = NULL;
cudaMalloc(&d_current_injections, XSIZE*YSIZE*sizeof(float));
float *thresholds_for_action_potentials = NULL;
cudaMalloc(&thresholds_for_action_potentials, XSIZE*YSIZE*sizeof(float));
float *last_spike_time_of_each_neuron = NULL;
cudaMalloc(&last_spike_time_of_each_neuron, XSIZE*YSIZE*sizeof(float));
float *resting_potentials = NULL;
cudaMalloc(&resting_potentials, XSIZE*YSIZE*sizeof(float));
float current_time_in_seconds = 1;
float timestep = 1;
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
izhikevich_update_membrane_potentials_kernel<<<gridBlock,threadBlock>>>(d_membrane_potentials_v,d_states_u,d_param_a,d_param_b,d_current_injections,thresholds_for_action_potentials,last_spike_time_of_each_neuron,resting_potentials,current_time_in_seconds,timestep,total_number_of_neurons);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
izhikevich_update_membrane_potentials_kernel<<<gridBlock,threadBlock>>>(d_membrane_potentials_v,d_states_u,d_param_a,d_param_b,d_current_injections,thresholds_for_action_potentials,last_spike_time_of_each_neuron,resting_potentials,current_time_in_seconds,timestep,total_number_of_neurons);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
izhikevich_update_membrane_potentials_kernel<<<gridBlock,threadBlock>>>(d_membrane_potentials_v,d_states_u,d_param_a,d_param_b,d_current_injections,thresholds_for_action_potentials,last_spike_time_of_each_neuron,resting_potentials,current_time_in_seconds,timestep,total_number_of_neurons);
cudaDeviceSynchronize();
}
cudaFree(d_membrane_potentials_v);
cudaFree(d_states_u);
cudaFree(d_param_a);
cudaFree(d_param_b);
cudaFree(d_current_injections);
cudaFree(thresholds_for_action_potentials);
cudaFree(last_spike_time_of_each_neuron);
cudaFree(resting_potentials);
}