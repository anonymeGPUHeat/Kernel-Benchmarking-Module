#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "sort_boxes_by_indexes_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *filtered_box = NULL;
cudaMalloc(&filtered_box, XSIZE*YSIZE*sizeof(float));
int *filtered_label = NULL;
cudaMalloc(&filtered_label, XSIZE*YSIZE*sizeof(int));
int *filtered_dir = NULL;
cudaMalloc(&filtered_dir, XSIZE*YSIZE*sizeof(int));
float *box_for_nms = NULL;
cudaMalloc(&box_for_nms, XSIZE*YSIZE*sizeof(float));
int *indexes = NULL;
cudaMalloc(&indexes, XSIZE*YSIZE*sizeof(int));
int filter_count = 2;
float *sorted_filtered_boxes = NULL;
cudaMalloc(&sorted_filtered_boxes, XSIZE*YSIZE*sizeof(float));
int *sorted_filtered_label = NULL;
cudaMalloc(&sorted_filtered_label, XSIZE*YSIZE*sizeof(int));
int *sorted_filtered_dir = NULL;
cudaMalloc(&sorted_filtered_dir, XSIZE*YSIZE*sizeof(int));
float *sorted_box_for_nms = NULL;
cudaMalloc(&sorted_box_for_nms, XSIZE*YSIZE*sizeof(float));
const int num_box_corners = 1;
const int num_output_box_feature = 1;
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
sort_boxes_by_indexes_kernel<<<gridBlock,threadBlock>>>(filtered_box,filtered_label,filtered_dir,box_for_nms,indexes,filter_count,sorted_filtered_boxes,sorted_filtered_label,sorted_filtered_dir,sorted_box_for_nms,num_box_corners,num_output_box_feature);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
sort_boxes_by_indexes_kernel<<<gridBlock,threadBlock>>>(filtered_box,filtered_label,filtered_dir,box_for_nms,indexes,filter_count,sorted_filtered_boxes,sorted_filtered_label,sorted_filtered_dir,sorted_box_for_nms,num_box_corners,num_output_box_feature);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
sort_boxes_by_indexes_kernel<<<gridBlock,threadBlock>>>(filtered_box,filtered_label,filtered_dir,box_for_nms,indexes,filter_count,sorted_filtered_boxes,sorted_filtered_label,sorted_filtered_dir,sorted_box_for_nms,num_box_corners,num_output_box_feature);
cudaDeviceSynchronize();
}
cudaFree(filtered_box);
cudaFree(filtered_label);
cudaFree(filtered_dir);
cudaFree(box_for_nms);
cudaFree(indexes);
cudaFree(sorted_filtered_boxes);
cudaFree(sorted_filtered_label);
cudaFree(sorted_filtered_dir);
cudaFree(sorted_box_for_nms);
}