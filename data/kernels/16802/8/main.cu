#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include "gpu_init_equilibrium.cu"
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
double *f0 = NULL;
cudaMalloc(&f0, XSIZE*YSIZE*sizeof(double));
double *f1 = NULL;
cudaMalloc(&f1, XSIZE*YSIZE*sizeof(double));
double *h0 = NULL;
cudaMalloc(&h0, XSIZE*YSIZE*sizeof(double));
double *h1 = NULL;
cudaMalloc(&h1, XSIZE*YSIZE*sizeof(double));
double *temp0 = NULL;
cudaMalloc(&temp0, XSIZE*YSIZE*sizeof(double));
double *temp1 = NULL;
cudaMalloc(&temp1, XSIZE*YSIZE*sizeof(double));
double *r = NULL;
cudaMalloc(&r, XSIZE*YSIZE*sizeof(double));
double *c = NULL;
cudaMalloc(&c, XSIZE*YSIZE*sizeof(double));
double *u = NULL;
cudaMalloc(&u, XSIZE*YSIZE*sizeof(double));
double *v = NULL;
cudaMalloc(&v, XSIZE*YSIZE*sizeof(double));
double *w = NULL;
cudaMalloc(&w, XSIZE*YSIZE*sizeof(double));
double *ex = NULL;
cudaMalloc(&ex, XSIZE*YSIZE*sizeof(double));
double *ey = NULL;
cudaMalloc(&ey, XSIZE*YSIZE*sizeof(double));
double *ez = NULL;
cudaMalloc(&ez, XSIZE*YSIZE*sizeof(double));
double *temp = NULL;
cudaMalloc(&temp, XSIZE*YSIZE*sizeof(double));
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
gpu_init_equilibrium<<<gridBlock,threadBlock>>>(f0,f1,h0,h1,temp0,temp1,r,c,u,v,w,ex,ey,ez,temp);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 1; ++loop_counter) {
gpu_init_equilibrium<<<gridBlock,threadBlock>>>(f0,f1,h0,h1,temp0,temp1,r,c,u,v,w,ex,ey,ez,temp);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStart();
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
gpu_init_equilibrium<<<gridBlock,threadBlock>>>(f0,f1,h0,h1,temp0,temp1,r,c,u,v,w,ex,ey,ez,temp);
err = cudaGetLastError();
if (err != cudaSuccess) { printf("[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\n", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }
cudaDeviceSynchronize();
}
cudaProfilerStop();
cudaFree(f0);
cudaFree(f1);
cudaFree(h0);
cudaFree(h1);
cudaFree(temp0);
cudaFree(temp1);
cudaFree(r);
cudaFree(c);
cudaFree(u);
cudaFree(v);
cudaFree(w);
cudaFree(ex);
cudaFree(ey);
cudaFree(ez);
cudaFree(temp);
}
}
}