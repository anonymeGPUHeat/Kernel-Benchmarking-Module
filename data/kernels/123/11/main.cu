#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "resampleFeaturesKernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *u = NULL;
cudaMalloc(&u, XSIZE*YSIZE*sizeof(double));
double *v = NULL;
cudaMalloc(&v, XSIZE*YSIZE*sizeof(double));
double *d = NULL;
cudaMalloc(&d, XSIZE*YSIZE*sizeof(double));
double *vu = NULL;
cudaMalloc(&vu, XSIZE*YSIZE*sizeof(double));
double *vv = NULL;
cudaMalloc(&vv, XSIZE*YSIZE*sizeof(double));
double *vd = NULL;
cudaMalloc(&vd, XSIZE*YSIZE*sizeof(double));
double *weights = NULL;
cudaMalloc(&weights, XSIZE*YSIZE*sizeof(double));
double *randvals = NULL;
cudaMalloc(&randvals, XSIZE*YSIZE*sizeof(double));
int n_features = 1;
double *u_sampled = NULL;
cudaMalloc(&u_sampled, XSIZE*YSIZE*sizeof(double));
double *v_sampled = NULL;
cudaMalloc(&v_sampled, XSIZE*YSIZE*sizeof(double));
double *d_sampled = NULL;
cudaMalloc(&d_sampled, XSIZE*YSIZE*sizeof(double));
double *vu_sampled = NULL;
cudaMalloc(&vu_sampled, XSIZE*YSIZE*sizeof(double));
double *vv_sampled = NULL;
cudaMalloc(&vv_sampled, XSIZE*YSIZE*sizeof(double));
double *vd_sampled = NULL;
cudaMalloc(&vd_sampled, XSIZE*YSIZE*sizeof(double));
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
resampleFeaturesKernel<<<gridBlock,threadBlock>>>(u,v,d,vu,vv,vd,weights,randvals,n_features,u_sampled,v_sampled,d_sampled,vu_sampled,vv_sampled,vd_sampled);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
resampleFeaturesKernel<<<gridBlock,threadBlock>>>(u,v,d,vu,vv,vd,weights,randvals,n_features,u_sampled,v_sampled,d_sampled,vu_sampled,vv_sampled,vd_sampled);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
resampleFeaturesKernel<<<gridBlock,threadBlock>>>(u,v,d,vu,vv,vd,weights,randvals,n_features,u_sampled,v_sampled,d_sampled,vu_sampled,vv_sampled,vd_sampled);
cudaDeviceSynchronize();
}
cudaFree(u);
cudaFree(v);
cudaFree(d);
cudaFree(vu);
cudaFree(vv);
cudaFree(vd);
cudaFree(weights);
cudaFree(randvals);
cudaFree(u_sampled);
cudaFree(v_sampled);
cudaFree(d_sampled);
cudaFree(vu_sampled);
cudaFree(vv_sampled);
cudaFree(vd_sampled);
}