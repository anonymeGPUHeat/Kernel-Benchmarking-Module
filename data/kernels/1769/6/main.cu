#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "wlcss_cuda_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int32_t *d_mss = NULL;
cudaMalloc(&d_mss, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_mss_offsets = NULL;
cudaMalloc(&d_mss_offsets, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_ts = NULL;
cudaMalloc(&d_ts, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_ss = NULL;
cudaMalloc(&d_ss, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_tlen = NULL;
cudaMalloc(&d_tlen, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_toffsets = NULL;
cudaMalloc(&d_toffsets, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_slen = NULL;
cudaMalloc(&d_slen, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_soffsets = NULL;
cudaMalloc(&d_soffsets, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_params = NULL;
cudaMalloc(&d_params, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_tmp_windows = NULL;
cudaMalloc(&d_tmp_windows, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_tmp_windows_offsets = NULL;
cudaMalloc(&d_tmp_windows_offsets, XSIZE*YSIZE*sizeof(int32_t));
int32_t *d_3d_cost_matrix = NULL;
cudaMalloc(&d_3d_cost_matrix, XSIZE*YSIZE*sizeof(int32_t));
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
wlcss_cuda_kernel<<<gridBlock,threadBlock>>>(d_mss,d_mss_offsets,d_ts,d_ss,d_tlen,d_toffsets,d_slen,d_soffsets,d_params,d_tmp_windows,d_tmp_windows_offsets,d_3d_cost_matrix);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
wlcss_cuda_kernel<<<gridBlock,threadBlock>>>(d_mss,d_mss_offsets,d_ts,d_ss,d_tlen,d_toffsets,d_slen,d_soffsets,d_params,d_tmp_windows,d_tmp_windows_offsets,d_3d_cost_matrix);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
wlcss_cuda_kernel<<<gridBlock,threadBlock>>>(d_mss,d_mss_offsets,d_ts,d_ss,d_tlen,d_toffsets,d_slen,d_soffsets,d_params,d_tmp_windows,d_tmp_windows_offsets,d_3d_cost_matrix);
cudaDeviceSynchronize();
}
cudaFree(d_mss);
cudaFree(d_mss_offsets);
cudaFree(d_ts);
cudaFree(d_ss);
cudaFree(d_tlen);
cudaFree(d_toffsets);
cudaFree(d_slen);
cudaFree(d_soffsets);
cudaFree(d_params);
cudaFree(d_tmp_windows);
cudaFree(d_tmp_windows_offsets);
cudaFree(d_3d_cost_matrix);
}