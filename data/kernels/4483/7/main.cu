#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "ac_kernel1.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *d_state_transition = NULL;
cudaMalloc(&d_state_transition, XSIZE*YSIZE*sizeof(int));
unsigned int *d_state_supply = NULL;
cudaMalloc(&d_state_supply, XSIZE*YSIZE*sizeof(unsigned int));
unsigned int *d_state_final = NULL;
cudaMalloc(&d_state_final, XSIZE*YSIZE*sizeof(unsigned int));
unsigned char *d_text = NULL;
cudaMalloc(&d_text, XSIZE*YSIZE*sizeof(unsigned char));
unsigned int *d_out = NULL;
cudaMalloc(&d_out, XSIZE*YSIZE*sizeof(unsigned int));
size_t pitch = 2;
int m = 2;
int n = XSIZE*YSIZE;
int p_size = XSIZE*YSIZE;
int alphabet = 2;
int numBlocks = 1;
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
ac_kernel1<<<gridBlock,threadBlock>>>(d_state_transition,d_state_supply,d_state_final,d_text,d_out,pitch,m,n,p_size,alphabet,numBlocks);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
ac_kernel1<<<gridBlock,threadBlock>>>(d_state_transition,d_state_supply,d_state_final,d_text,d_out,pitch,m,n,p_size,alphabet,numBlocks);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
ac_kernel1<<<gridBlock,threadBlock>>>(d_state_transition,d_state_supply,d_state_final,d_text,d_out,pitch,m,n,p_size,alphabet,numBlocks);
cudaDeviceSynchronize();
}
cudaFree(d_state_transition);
cudaFree(d_state_supply);
cudaFree(d_state_final);
cudaFree(d_text);
cudaFree(d_out);
}