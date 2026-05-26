#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include "conductance_move_spikes_towards_synapses_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[9][2] = {{1,1024},{4,256},{8,128},{16,64},{32,32},{4,128},{8,64},{1024,1},{512,2}};

// Driver API error checking — used by green context setup
#define CHECK_CU(call) do { \
CUresult _err = (call); \
if (_err != CUDA_SUCCESS) { \
const char *_n, *_s; \
cuGetErrorName(_err, &_n); \
cuGetErrorString(_err, &_s); \
fprintf(stderr, "[CU ERROR] %s: %s at %s:%d\n", _n, _s, __FILE__, __LINE__); \
exit(EXIT_FAILURE); \
} \
} while(0)

#define CHECK_RT(call) do { \
cudaError_t _err = (call); \
if (_err != cudaSuccess) { \
fprintf(stderr, "[RT ERROR] %s at %s:%d\n", cudaGetErrorString(_err), __FILE__, __LINE__); \
exit(EXIT_FAILURE); \
} \
} while(0)
int main(int argc, char **argv) {
int devIdx = 0; // CUDA device index — always 0 on single-GPU systems
cudaSetDevice(0);
char* p;
int matrix_start = (argc > 1) ? strtol(argv[1], &p, 10) : 0;
int matrix_end   = (argc > 2) ? strtol(argv[2], &p, 10) : 7;

// --- Green context: one-time device-level setup ---
CUdevice cuDevice;
CHECK_CU(cuDeviceGet(&cuDevice, devIdx));
CUdevResource fullSMs;
CHECK_CU(cuDeviceGetDevResource(cuDevice, &fullSMs, CU_DEV_RESOURCE_TYPE_SM));
// Split: minCount=SM_SPLIT_MIN_COUNT → victim gets the larger slice (6 SMs on
// an 8-SM Orin), remainder (2 SMs) is reserved for the enemy process.
CUdevResource victimSlice, enemySlice;
unsigned int nbGroups = 1;
CHECK_CU(cuDevSmResourceSplitByCount(&victimSlice, &nbGroups, &fullSMs, &enemySlice, 0, 5));
CUdevResourceDesc descVictim;
CHECK_CU(cuDevResourceGenerateDesc(&descVictim, &victimSlice, 1));
CUgreenCtx victimGCtx;
CHECK_CU(cuGreenCtxCreate(&victimGCtx, descVictim, cuDevice, CU_GREEN_CTX_DEFAULT_STREAM));
CUstream victimStream;
CHECK_CU(cuGreenCtxStreamCreate(&victimStream, victimGCtx, CU_STREAM_NON_BLOCKING, 0));
// Verify the driver gave us the expected slice
CUdevResource verify;
CHECK_CU(cuGreenCtxGetDevResource(victimGCtx, &verify, CU_DEV_RESOURCE_TYPE_SM));
printf("[VICTIM] Green context active — %u SMs assigned\n", verify.sm.smCount);

for(int matrix_idx=matrix_start; matrix_idx<matrix_end; matrix_idx++){
for(int block_idx=0; block_idx<9; block_idx++){
int XSIZE=matrices_[matrix_idx][0], YSIZE=matrices_[matrix_idx][1];
int BLOCKX=blocks_[block_idx][0],   BLOCKY=blocks_[block_idx][1];
int *d_spikes_travelling_to_synapse = NULL;
cudaMalloc(&d_spikes_travelling_to_synapse, XSIZE*YSIZE*sizeof(int));
float current_time_in_seconds = 1;
int *circular_spikenum_buffer = NULL;
cudaMalloc(&circular_spikenum_buffer, XSIZE*YSIZE*sizeof(int));
int *spikeid_buffer = NULL;
cudaMalloc(&spikeid_buffer, XSIZE*YSIZE*sizeof(int));
int bufferloc = 1;
int buffersize = XSIZE*YSIZE;
int total_number_of_synapses = 1;
float *d_time_of_last_spike_to_reach_synapse = NULL;
cudaMalloc(&d_time_of_last_spike_to_reach_synapse, XSIZE*YSIZE*sizeof(float));
int *postsynaptic_neuron_indices = NULL;
cudaMalloc(&postsynaptic_neuron_indices, XSIZE*YSIZE*sizeof(int));
float *neuron_wise_conductance_trace = NULL;
cudaMalloc(&neuron_wise_conductance_trace, XSIZE*YSIZE*sizeof(float));
int *synaptic_decay_id = NULL;
cudaMalloc(&synaptic_decay_id, XSIZE*YSIZE*sizeof(int));
int total_number_of_neurons = 1;
float *d_synaptic_efficacies_or_weights = NULL;
cudaMalloc(&d_synaptic_efficacies_or_weights, XSIZE*YSIZE*sizeof(float));
float *d_biological_conductance_scaling_constants_lambda = NULL;
cudaMalloc(&d_biological_conductance_scaling_constants_lambda, XSIZE*YSIZE*sizeof(float));
float timestep = 1;
int iXSIZE = XSIZE;
int iYSIZE = YSIZE;
while(iXSIZE % BLOCKX != 0) { iXSIZE++; }
while(iYSIZE % BLOCKY != 0) { iYSIZE++; }
dim3 gridBlock(iXSIZE/BLOCKX, iYSIZE/BLOCKY);
dim3 threadBlock(BLOCKX, BLOCKY);
cudaError_t err;
cudaFree(0);
conductance_move_spikes_towards_synapses_kernel<<<gridBlock,threadBlock,0,victimStream>>>(d_spikes_travelling_to_synapse,current_time_in_seconds,circular_spikenum_buffer,spikeid_buffer,bufferloc,buffersize,total_number_of_synapses,d_time_of_last_spike_to_reach_synapse,postsynaptic_neuron_indices,neuron_wise_conductance_trace,synaptic_decay_id,total_number_of_neurons,d_synaptic_efficacies_or_weights,d_biological_conductance_scaling_constants_lambda,timestep);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaStreamSynchronize(victimStream);
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
conductance_move_spikes_towards_synapses_kernel<<<gridBlock,threadBlock,0,victimStream>>>(d_spikes_travelling_to_synapse,current_time_in_seconds,circular_spikenum_buffer,spikeid_buffer,bufferloc,buffersize,total_number_of_synapses,d_time_of_last_spike_to_reach_synapse,postsynaptic_neuron_indices,neuron_wise_conductance_trace,synaptic_decay_id,total_number_of_neurons,d_synaptic_efficacies_or_weights,d_biological_conductance_scaling_constants_lambda,timestep);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaStreamSynchronize(victimStream);
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
conductance_move_spikes_towards_synapses_kernel<<<gridBlock,threadBlock,0,victimStream>>>(d_spikes_travelling_to_synapse,current_time_in_seconds,circular_spikenum_buffer,spikeid_buffer,bufferloc,buffersize,total_number_of_synapses,d_time_of_last_spike_to_reach_synapse,postsynaptic_neuron_indices,neuron_wise_conductance_trace,synaptic_decay_id,total_number_of_neurons,d_synaptic_efficacies_or_weights,d_biological_conductance_scaling_constants_lambda,timestep);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaStreamSynchronize(victimStream);
}
cudaProfilerStop();
cudaFree(d_spikes_travelling_to_synapse);
cudaFree(circular_spikenum_buffer);
cudaFree(spikeid_buffer);
cudaFree(d_time_of_last_spike_to_reach_synapse);
cudaFree(postsynaptic_neuron_indices);
cudaFree(neuron_wise_conductance_trace);
cudaFree(synaptic_decay_id);
cudaFree(d_synaptic_efficacies_or_weights);
cudaFree(d_biological_conductance_scaling_constants_lambda);
}
}

// --- Green context teardown ---
CHECK_CU(cuStreamDestroy(victimStream));
CHECK_CU(cuGreenCtxDestroy(victimGCtx));
}