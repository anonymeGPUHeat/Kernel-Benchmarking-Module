#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "check_for_generator_spikes_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *d_neuron_ids_for_stimulus = NULL;
cudaMalloc(&d_neuron_ids_for_stimulus, XSIZE*YSIZE*sizeof(int));
float *d_spike_times_for_stimulus = NULL;
cudaMalloc(&d_spike_times_for_stimulus, XSIZE*YSIZE*sizeof(float));
float *d_last_spike_time_of_each_neuron = NULL;
cudaMalloc(&d_last_spike_time_of_each_neuron, XSIZE*YSIZE*sizeof(float));
unsigned char *d_bitarray_of_neuron_spikes = NULL;
cudaMalloc(&d_bitarray_of_neuron_spikes, XSIZE*YSIZE*sizeof(unsigned char));
int bitarray_length = 1;
int bitarray_maximum_axonal_delay_in_timesteps = 1;
float current_time_in_seconds = 1;
float timestep = 1;
size_t number_of_spikes_in_stimulus = 1;
bool high_fidelity_spike_flag = 1;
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
check_for_generator_spikes_kernel<<<gridBlock,threadBlock>>>(d_neuron_ids_for_stimulus,d_spike_times_for_stimulus,d_last_spike_time_of_each_neuron,d_bitarray_of_neuron_spikes,bitarray_length,bitarray_maximum_axonal_delay_in_timesteps,current_time_in_seconds,timestep,number_of_spikes_in_stimulus,high_fidelity_spike_flag);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
check_for_generator_spikes_kernel<<<gridBlock,threadBlock>>>(d_neuron_ids_for_stimulus,d_spike_times_for_stimulus,d_last_spike_time_of_each_neuron,d_bitarray_of_neuron_spikes,bitarray_length,bitarray_maximum_axonal_delay_in_timesteps,current_time_in_seconds,timestep,number_of_spikes_in_stimulus,high_fidelity_spike_flag);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
check_for_generator_spikes_kernel<<<gridBlock,threadBlock>>>(d_neuron_ids_for_stimulus,d_spike_times_for_stimulus,d_last_spike_time_of_each_neuron,d_bitarray_of_neuron_spikes,bitarray_length,bitarray_maximum_axonal_delay_in_timesteps,current_time_in_seconds,timestep,number_of_spikes_in_stimulus,high_fidelity_spike_flag);
cudaDeviceSynchronize();
}
cudaFree(d_neuron_ids_for_stimulus);
cudaFree(d_spike_times_for_stimulus);
cudaFree(d_last_spike_time_of_each_neuron);
cudaFree(d_bitarray_of_neuron_spikes);
}