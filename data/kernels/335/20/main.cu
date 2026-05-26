#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "poisson_update_membrane_potentials_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
curandState_t *d_states = NULL;
cudaMalloc(&d_states, XSIZE*YSIZE*sizeof(curandState_t));
float *d_rates = NULL;
cudaMalloc(&d_rates, XSIZE*YSIZE*sizeof(float));
float *d_membrane_potentials_v = NULL;
cudaMalloc(&d_membrane_potentials_v, XSIZE*YSIZE*sizeof(float));
float timestep = 1;
float *d_thresholds_for_action_potential_spikes = NULL;
cudaMalloc(&d_thresholds_for_action_potential_spikes, XSIZE*YSIZE*sizeof(float));
size_t total_number_of_input_neurons = 1;
int current_stimulus_index = 1;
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
poisson_update_membrane_potentials_kernel<<<gridBlock,threadBlock>>>(d_states,d_rates,d_membrane_potentials_v,timestep,d_thresholds_for_action_potential_spikes,total_number_of_input_neurons,current_stimulus_index);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
poisson_update_membrane_potentials_kernel<<<gridBlock,threadBlock>>>(d_states,d_rates,d_membrane_potentials_v,timestep,d_thresholds_for_action_potential_spikes,total_number_of_input_neurons,current_stimulus_index);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
poisson_update_membrane_potentials_kernel<<<gridBlock,threadBlock>>>(d_states,d_rates,d_membrane_potentials_v,timestep,d_thresholds_for_action_potential_spikes,total_number_of_input_neurons,current_stimulus_index);
cudaDeviceSynchronize();
}
cudaFree(d_states);
cudaFree(d_rates);
cudaFree(d_membrane_potentials_v);
cudaFree(d_thresholds_for_action_potential_spikes);
}