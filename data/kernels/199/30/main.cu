#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "gpu_Filter_peaks_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
unsigned int *d_new_peak_list_DM = NULL;
cudaMalloc(&d_new_peak_list_DM, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_new_peak_list_TS = NULL;
cudaMalloc(&d_new_peak_list_TS, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_new_peak_list_BW = NULL;
cudaMalloc(&d_new_peak_list_BW, XSIZE*YSIZE*sizeof(unsigned int));
float *d_new_peak_list_SNR = NULL;
cudaMalloc(&d_new_peak_list_SNR, XSIZE*YSIZE*sizeof(float));
unsigned int *d_peak_list_DM = NULL;
cudaMalloc(&d_peak_list_DM, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_peak_list_TS = NULL;
cudaMalloc(&d_peak_list_TS, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_peak_list_BW = NULL;
cudaMalloc(&d_peak_list_BW, XSIZE*YSIZE*sizeof(unsigned int));
float *d_peak_list_SNR = NULL;
cudaMalloc(&d_peak_list_SNR, XSIZE*YSIZE*sizeof(float));
unsigned int nElements = 1;
unsigned int max_distance = 1;
int nLoops = 1;
int max_list_pos = 1;
int *gmem_pos = NULL;
cudaMalloc(&gmem_pos, XSIZE*YSIZE*sizeof(int));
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
gpu_Filter_peaks_kernel<<<gridBlock,threadBlock>>>(d_new_peak_list_DM,d_new_peak_list_TS,d_new_peak_list_BW,d_new_peak_list_SNR,d_peak_list_DM,d_peak_list_TS,d_peak_list_BW,d_peak_list_SNR,nElements,max_distance,nLoops,max_list_pos,gmem_pos);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
gpu_Filter_peaks_kernel<<<gridBlock,threadBlock>>>(d_new_peak_list_DM,d_new_peak_list_TS,d_new_peak_list_BW,d_new_peak_list_SNR,d_peak_list_DM,d_peak_list_TS,d_peak_list_BW,d_peak_list_SNR,nElements,max_distance,nLoops,max_list_pos,gmem_pos);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
gpu_Filter_peaks_kernel<<<gridBlock,threadBlock>>>(d_new_peak_list_DM,d_new_peak_list_TS,d_new_peak_list_BW,d_new_peak_list_SNR,d_peak_list_DM,d_peak_list_TS,d_peak_list_BW,d_peak_list_SNR,nElements,max_distance,nLoops,max_list_pos,gmem_pos);
cudaDeviceSynchronize();
}
cudaFree(d_new_peak_list_DM);
cudaFree(d_new_peak_list_TS);
cudaFree(d_new_peak_list_BW);
cudaFree(d_new_peak_list_SNR);
cudaFree(d_peak_list_DM);
cudaFree(d_peak_list_TS);
cudaFree(d_peak_list_BW);
cudaFree(d_peak_list_SNR);
cudaFree(gmem_pos);
}