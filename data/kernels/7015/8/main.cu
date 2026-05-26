#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kernel_weight_update_2.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int layer_id = 1;
int *l = NULL;
cudaMalloc(&l, XSIZE*YSIZE*sizeof(int));
int *s_ext = NULL;
cudaMalloc(&s_ext, XSIZE*YSIZE*sizeof(int));
int *sw_ext = NULL;
cudaMalloc(&sw_ext, XSIZE*YSIZE*sizeof(int));
float *z_ext_arr = NULL;
cudaMalloc(&z_ext_arr, XSIZE*YSIZE*sizeof(float));
float *a_ext_arr = NULL;
cudaMalloc(&a_ext_arr, XSIZE*YSIZE*sizeof(float));
float *t_arr = NULL;
cudaMalloc(&t_arr, XSIZE*YSIZE*sizeof(float));
float *gjl_ext = NULL;
cudaMalloc(&gjl_ext, XSIZE*YSIZE*sizeof(float));
float *w_ext_arr = NULL;
cudaMalloc(&w_ext_arr, XSIZE*YSIZE*sizeof(float));
float *dw_ext_arr = NULL;
cudaMalloc(&dw_ext_arr, XSIZE*YSIZE*sizeof(float));
float eta = 1;
float alpha = 2;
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
kernel_weight_update_2<<<gridBlock,threadBlock>>>(layer_id,l,s_ext,sw_ext,z_ext_arr,a_ext_arr,t_arr,gjl_ext,w_ext_arr,dw_ext_arr,eta,alpha);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kernel_weight_update_2<<<gridBlock,threadBlock>>>(layer_id,l,s_ext,sw_ext,z_ext_arr,a_ext_arr,t_arr,gjl_ext,w_ext_arr,dw_ext_arr,eta,alpha);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kernel_weight_update_2<<<gridBlock,threadBlock>>>(layer_id,l,s_ext,sw_ext,z_ext_arr,a_ext_arr,t_arr,gjl_ext,w_ext_arr,dw_ext_arr,eta,alpha);
cudaDeviceSynchronize();
}
cudaFree(l);
cudaFree(s_ext);
cudaFree(sw_ext);
cudaFree(z_ext_arr);
cudaFree(a_ext_arr);
cudaFree(t_arr);
cudaFree(gjl_ext);
cudaFree(w_ext_arr);
cudaFree(dw_ext_arr);
}