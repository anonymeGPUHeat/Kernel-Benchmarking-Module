#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "histogram_kernel.cu"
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
float *magnitude = NULL;
cudaMalloc(&magnitude, XSIZE*YSIZE*sizeof(float));
float *phase = NULL;
cudaMalloc(&phase, XSIZE*YSIZE*sizeof(float));
float *histograms = NULL;
cudaMalloc(&histograms, XSIZE*YSIZE*sizeof(float));
int input_width = XSIZE;
int input_height = YSIZE;
int cell_grid_width = XSIZE;
int cell_grid_height = YSIZE;
int magnitude_step = 1;
int phase_step = 1;
int histograms_step = 1;
int cell_width = XSIZE;
int cell_height = YSIZE;
int num_bins = 1;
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
histogram_kernel<<<gridBlock,threadBlock>>>(magnitude,phase,histograms,input_width,input_height,cell_grid_width,cell_grid_height,magnitude_step,phase_step,histograms_step,cell_width,cell_height,num_bins);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
histogram_kernel<<<gridBlock,threadBlock>>>(magnitude,phase,histograms,input_width,input_height,cell_grid_width,cell_grid_height,magnitude_step,phase_step,histograms_step,cell_width,cell_height,num_bins);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
histogram_kernel<<<gridBlock,threadBlock>>>(magnitude,phase,histograms,input_width,input_height,cell_grid_width,cell_grid_height,magnitude_step,phase_step,histograms_step,cell_width,cell_height,num_bins);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(magnitude);
cudaFree(phase);
cudaFree(histograms);
}
}
}