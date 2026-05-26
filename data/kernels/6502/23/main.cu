#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "sd_t_s1_5_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
size_t h1d = 1;
size_t h2d = 1;
size_t h3d = 1;
size_t p4d = 1;
size_t p5d = 1;
size_t p6d = 1;
size_t p4ld_t2 = 1;
size_t h1ld_t2 = 1;
size_t h3ld_v2 = 1;
size_t h2ld_v2 = 1;
size_t p6ld_v2 = 1;
size_t p5ld_v2 = 1;
size_t h3ld_t3 = 1;
size_t h2ld_t3 = 1;
size_t h1ld_t3 = 1;
size_t p6ld_t3 = 1;
size_t p5ld_t3 = 1;
size_t p4ld_t3 = 1;
double *t3d = NULL;
cudaMalloc(&t3d, XSIZE*YSIZE*sizeof(double));
double *t2_d = NULL;
cudaMalloc(&t2_d, XSIZE*YSIZE*sizeof(double));
double *v2_d = NULL;
cudaMalloc(&v2_d, XSIZE*YSIZE*sizeof(double));
size_t p4 = 1;
size_t total_x = 1;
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
sd_t_s1_5_kernel<<<gridBlock,threadBlock>>>(h1d,h2d,h3d,p4d,p5d,p6d,p4ld_t2,h1ld_t2,h3ld_v2,h2ld_v2,p6ld_v2,p5ld_v2,h3ld_t3,h2ld_t3,h1ld_t3,p6ld_t3,p5ld_t3,p4ld_t3,t3d,t2_d,v2_d,p4,total_x);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
sd_t_s1_5_kernel<<<gridBlock,threadBlock>>>(h1d,h2d,h3d,p4d,p5d,p6d,p4ld_t2,h1ld_t2,h3ld_v2,h2ld_v2,p6ld_v2,p5ld_v2,h3ld_t3,h2ld_t3,h1ld_t3,p6ld_t3,p5ld_t3,p4ld_t3,t3d,t2_d,v2_d,p4,total_x);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
sd_t_s1_5_kernel<<<gridBlock,threadBlock>>>(h1d,h2d,h3d,p4d,p5d,p6d,p4ld_t2,h1ld_t2,h3ld_v2,h2ld_v2,p6ld_v2,p5ld_v2,h3ld_t3,h2ld_t3,h1ld_t3,p6ld_t3,p5ld_t3,p4ld_t3,t3d,t2_d,v2_d,p4,total_x);
cudaDeviceSynchronize();
}
cudaFree(t3d);
cudaFree(t2_d);
cudaFree(v2_d);
}