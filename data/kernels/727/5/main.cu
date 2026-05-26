#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "masquelier_get_indices_to_apply_stdp.cu"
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
int *d_postsyns = NULL;
cudaMalloc(&d_postsyns, XSIZE*YSIZE*sizeof(int));
float *d_last_spike_time_of_each_neuron = NULL;
cudaMalloc(&d_last_spike_time_of_each_neuron, XSIZE*YSIZE*sizeof(float));
float *d_time_of_last_spike_to_reach_synapse = NULL;
cudaMalloc(&d_time_of_last_spike_to_reach_synapse, XSIZE*YSIZE*sizeof(float));
int *d_index_of_last_afferent_synapse_to_spike = NULL;
cudaMalloc(&d_index_of_last_afferent_synapse_to_spike, XSIZE*YSIZE*sizeof(int));
bool *d_isindexed_ltd_synapse_spike = NULL;
cudaMalloc(&d_isindexed_ltd_synapse_spike, XSIZE*YSIZE*sizeof(bool));
int *d_index_of_first_synapse_spiked_after_postneuron = NULL;
cudaMalloc(&d_index_of_first_synapse_spiked_after_postneuron, XSIZE*YSIZE*sizeof(int));
float currtime = 1;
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
cudaError_t err;
cudaFree(0);
masquelier_get_indices_to_apply_stdp<<<gridBlock,threadBlock>>>(d_postsyns,d_last_spike_time_of_each_neuron,d_time_of_last_spike_to_reach_synapse,d_index_of_last_afferent_synapse_to_spike,d_isindexed_ltd_synapse_spike,d_index_of_first_synapse_spiked_after_postneuron,currtime,d_plastic_synapse_indices,total_number_of_plastic_synapses);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
masquelier_get_indices_to_apply_stdp<<<gridBlock,threadBlock>>>(d_postsyns,d_last_spike_time_of_each_neuron,d_time_of_last_spike_to_reach_synapse,d_index_of_last_afferent_synapse_to_spike,d_isindexed_ltd_synapse_spike,d_index_of_first_synapse_spiked_after_postneuron,currtime,d_plastic_synapse_indices,total_number_of_plastic_synapses);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
masquelier_get_indices_to_apply_stdp<<<gridBlock,threadBlock>>>(d_postsyns,d_last_spike_time_of_each_neuron,d_time_of_last_spike_to_reach_synapse,d_index_of_last_afferent_synapse_to_spike,d_isindexed_ltd_synapse_spike,d_index_of_first_synapse_spiked_after_postneuron,currtime,d_plastic_synapse_indices,total_number_of_plastic_synapses);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(d_postsyns);
cudaFree(d_last_spike_time_of_each_neuron);
cudaFree(d_time_of_last_spike_to_reach_synapse);
cudaFree(d_index_of_last_afferent_synapse_to_spike);
cudaFree(d_isindexed_ltd_synapse_spike);
cudaFree(d_index_of_first_synapse_spiked_after_postneuron);
cudaFree(d_plastic_synapse_indices);
}
}
}