#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "lin2lin_resmpl_messy_gpu_kernel.cu"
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
float *dev_in_img = NULL;
cudaMalloc(&dev_in_img, XSIZE*YSIZE*sizeof(float));
float *dev_out_img = NULL;
cudaMalloc(&dev_out_img, XSIZE*YSIZE*sizeof(float));
float *dev_C0_tmp = NULL;
cudaMalloc(&dev_C0_tmp, XSIZE*YSIZE*sizeof(float));
float *dev_C1_tmp = NULL;
cudaMalloc(&dev_C1_tmp, XSIZE*YSIZE*sizeof(float));
float *dev_C2_tmp = NULL;
cudaMalloc(&dev_C2_tmp, XSIZE*YSIZE*sizeof(float));
int org_wd = 1;
int org_ht = 1;
int dst_wd = 1;
int dst_ht = 1;
int n_channels = 1;
float r = 1;
int hn = 1;
int wn = 1;
int xbd0 = 1;
int xbd1 = 1;
int ybd0 = 1;
int ybd1 = 1;
int *xas_const = NULL;
cudaMalloc(&xas_const, XSIZE*YSIZE*sizeof(int));
int *xbs_const = NULL;
cudaMalloc(&xbs_const, XSIZE*YSIZE*sizeof(int));
float *xwts_const = NULL;
cudaMalloc(&xwts_const, XSIZE*YSIZE*sizeof(float));
int *yas_const = NULL;
cudaMalloc(&yas_const, XSIZE*YSIZE*sizeof(int));
int *ybs_const = NULL;
cudaMalloc(&ybs_const, XSIZE*YSIZE*sizeof(int));
float *ywts_const = NULL;
cudaMalloc(&ywts_const, XSIZE*YSIZE*sizeof(float));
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
lin2lin_resmpl_messy_gpu_kernel<<<gridBlock,threadBlock>>>(dev_in_img,dev_out_img,dev_C0_tmp,dev_C1_tmp,dev_C2_tmp,org_wd,org_ht,dst_wd,dst_ht,n_channels,r,hn,wn,xbd0,xbd1,ybd0,ybd1,xas_const,xbs_const,xwts_const,yas_const,ybs_const,ywts_const);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
lin2lin_resmpl_messy_gpu_kernel<<<gridBlock,threadBlock>>>(dev_in_img,dev_out_img,dev_C0_tmp,dev_C1_tmp,dev_C2_tmp,org_wd,org_ht,dst_wd,dst_ht,n_channels,r,hn,wn,xbd0,xbd1,ybd0,ybd1,xas_const,xbs_const,xwts_const,yas_const,ybs_const,ywts_const);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
lin2lin_resmpl_messy_gpu_kernel<<<gridBlock,threadBlock>>>(dev_in_img,dev_out_img,dev_C0_tmp,dev_C1_tmp,dev_C2_tmp,org_wd,org_ht,dst_wd,dst_ht,n_channels,r,hn,wn,xbd0,xbd1,ybd0,ybd1,xas_const,xbs_const,xwts_const,yas_const,ybs_const,ywts_const);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(dev_in_img);
cudaFree(dev_out_img);
cudaFree(dev_C0_tmp);
cudaFree(dev_C1_tmp);
cudaFree(dev_C2_tmp);
cudaFree(xas_const);
cudaFree(xbs_const);
cudaFree(xwts_const);
cudaFree(yas_const);
cudaFree(ybs_const);
cudaFree(ywts_const);
}
}
}