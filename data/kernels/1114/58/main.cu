#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "set_segmented_nnz_num.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *d_rpt = NULL;
cudaMalloc(&d_rpt, XSIZE*YSIZE*sizeof(int));
int *d_col = NULL;
cudaMalloc(&d_col, XSIZE*YSIZE*sizeof(int));
int *d_nnz_num = NULL;
cudaMalloc(&d_nnz_num, XSIZE*YSIZE*sizeof(int));
int *d_group_seg = NULL;
cudaMalloc(&d_group_seg, XSIZE*YSIZE*sizeof(int));
int *d_offset = NULL;
cudaMalloc(&d_offset, XSIZE*YSIZE*sizeof(int));
size_t seg_size = XSIZE*YSIZE;
size_t seg_num = 1;
int M = 2;
int pad_M = 1;
int group_num_col = 1;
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
set_segmented_nnz_num<<<gridBlock,threadBlock>>>(d_rpt,d_col,d_nnz_num,d_group_seg,d_offset,seg_size,seg_num,M,pad_M,group_num_col);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
set_segmented_nnz_num<<<gridBlock,threadBlock>>>(d_rpt,d_col,d_nnz_num,d_group_seg,d_offset,seg_size,seg_num,M,pad_M,group_num_col);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
set_segmented_nnz_num<<<gridBlock,threadBlock>>>(d_rpt,d_col,d_nnz_num,d_group_seg,d_offset,seg_size,seg_num,M,pad_M,group_num_col);
cudaDeviceSynchronize();
}
cudaFree(d_rpt);
cudaFree(d_col);
cudaFree(d_nnz_num);
cudaFree(d_group_seg);
cudaFree(d_offset);
}