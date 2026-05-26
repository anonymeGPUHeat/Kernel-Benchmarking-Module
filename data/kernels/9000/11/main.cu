#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "dev_get_gravity_at_point.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float eps2 = 1;
float *eps = NULL;
cudaMalloc(&eps, XSIZE*YSIZE*sizeof(float));
float *xh = NULL;
cudaMalloc(&xh, XSIZE*YSIZE*sizeof(float));
float *yh = NULL;
cudaMalloc(&yh, XSIZE*YSIZE*sizeof(float));
float *zh = NULL;
cudaMalloc(&zh, XSIZE*YSIZE*sizeof(float));
float *xt = NULL;
cudaMalloc(&xt, XSIZE*YSIZE*sizeof(float));
float *yt = NULL;
cudaMalloc(&yt, XSIZE*YSIZE*sizeof(float));
float *zt = NULL;
cudaMalloc(&zt, XSIZE*YSIZE*sizeof(float));
float *ax = NULL;
cudaMalloc(&ax, XSIZE*YSIZE*sizeof(float));
float *ay = NULL;
cudaMalloc(&ay, XSIZE*YSIZE*sizeof(float));
float *az = NULL;
cudaMalloc(&az, XSIZE*YSIZE*sizeof(float));
int n = XSIZE*YSIZE;
float *field_m = NULL;
cudaMalloc(&field_m, XSIZE*YSIZE*sizeof(float));
float *fxh = NULL;
cudaMalloc(&fxh, XSIZE*YSIZE*sizeof(float));
float *fyh = NULL;
cudaMalloc(&fyh, XSIZE*YSIZE*sizeof(float));
float *fzh = NULL;
cudaMalloc(&fzh, XSIZE*YSIZE*sizeof(float));
float *fxt = NULL;
cudaMalloc(&fxt, XSIZE*YSIZE*sizeof(float));
float *fyt = NULL;
cudaMalloc(&fyt, XSIZE*YSIZE*sizeof(float));
float *fzt = NULL;
cudaMalloc(&fzt, XSIZE*YSIZE*sizeof(float));
int n_field = 1;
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
dev_get_gravity_at_point<<<gridBlock,threadBlock>>>(eps2,eps,xh,yh,zh,xt,yt,zt,ax,ay,az,n,field_m,fxh,fyh,fzh,fxt,fyt,fzt,n_field);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
dev_get_gravity_at_point<<<gridBlock,threadBlock>>>(eps2,eps,xh,yh,zh,xt,yt,zt,ax,ay,az,n,field_m,fxh,fyh,fzh,fxt,fyt,fzt,n_field);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
dev_get_gravity_at_point<<<gridBlock,threadBlock>>>(eps2,eps,xh,yh,zh,xt,yt,zt,ax,ay,az,n,field_m,fxh,fyh,fzh,fxt,fyt,fzt,n_field);
cudaDeviceSynchronize();
}
cudaFree(eps);
cudaFree(xh);
cudaFree(yh);
cudaFree(zh);
cudaFree(xt);
cudaFree(yt);
cudaFree(zt);
cudaFree(ax);
cudaFree(ay);
cudaFree(az);
cudaFree(field_m);
cudaFree(fxh);
cudaFree(fyh);
cudaFree(fzh);
cudaFree(fxt);
cudaFree(fyt);
cudaFree(fzt);
}