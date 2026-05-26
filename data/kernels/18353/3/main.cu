#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "awkward_Content_getitem_next_missing_jagged_getmaskstartstop_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int64_t *prefixed_index = NULL;
cudaMalloc(&prefixed_index, XSIZE*YSIZE*sizeof(int64_t));
int64_t *index_in = NULL;
cudaMalloc(&index_in, XSIZE*YSIZE*sizeof(int64_t));
int64_t *offsets_in = NULL;
cudaMalloc(&offsets_in, XSIZE*YSIZE*sizeof(int64_t));
int64_t *mask_out = NULL;
cudaMalloc(&mask_out, XSIZE*YSIZE*sizeof(int64_t));
int64_t *starts_out = NULL;
cudaMalloc(&starts_out, XSIZE*YSIZE*sizeof(int64_t));
int64_t *stops_out = NULL;
cudaMalloc(&stops_out, XSIZE*YSIZE*sizeof(int64_t));
int64_t length = 1;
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
awkward_Content_getitem_next_missing_jagged_getmaskstartstop_kernel<<<gridBlock,threadBlock>>>(prefixed_index,index_in,offsets_in,mask_out,starts_out,stops_out,length);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
awkward_Content_getitem_next_missing_jagged_getmaskstartstop_kernel<<<gridBlock,threadBlock>>>(prefixed_index,index_in,offsets_in,mask_out,starts_out,stops_out,length);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
awkward_Content_getitem_next_missing_jagged_getmaskstartstop_kernel<<<gridBlock,threadBlock>>>(prefixed_index,index_in,offsets_in,mask_out,starts_out,stops_out,length);
cudaDeviceSynchronize();
}
cudaFree(prefixed_index);
cudaFree(index_in);
cudaFree(offsets_in);
cudaFree(mask_out);
cudaFree(starts_out);
cudaFree(stops_out);
}