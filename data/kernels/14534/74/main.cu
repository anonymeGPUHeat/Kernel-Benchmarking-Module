#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "apply_gradient_with_weight_decay_util_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float2 __restrict *gradient = NULL;
cudaMalloc(&gradient, XSIZE*YSIZE*sizeof(const float2 __restrict));
const float2 __restrict *learning_rates = NULL;
cudaMalloc(&learning_rates, XSIZE*YSIZE*sizeof(const float2 __restrict));
float2 __restrict *weights = NULL;
cudaMalloc(&weights, XSIZE*YSIZE*sizeof(float2 __restrict));
float weight_decay = 1;
int elem_count = 1;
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
apply_gradient_with_weight_decay_util_kernel<<<gridBlock,threadBlock>>>(gradient,learning_rates,weights,weight_decay,elem_count);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
apply_gradient_with_weight_decay_util_kernel<<<gridBlock,threadBlock>>>(gradient,learning_rates,weights,weight_decay,elem_count);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
apply_gradient_with_weight_decay_util_kernel<<<gridBlock,threadBlock>>>(gradient,learning_rates,weights,weight_decay,elem_count);
cudaDeviceSynchronize();
}
cudaFree(gradient);
cudaFree(learning_rates);
cudaFree(weights);
}