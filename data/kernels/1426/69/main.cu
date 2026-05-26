#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "filter_kernel.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float *box_preds = NULL;
cudaMalloc(&box_preds, XSIZE*YSIZE*sizeof(const float));
const float *cls_preds = NULL;
cudaMalloc(&cls_preds, XSIZE*YSIZE*sizeof(const float));
const float *dir_preds = NULL;
cudaMalloc(&dir_preds, XSIZE*YSIZE*sizeof(const float));
const int *anchor_mask = NULL;
cudaMalloc(&anchor_mask, XSIZE*YSIZE*sizeof(const int));
const float *dev_anchors_px = NULL;
cudaMalloc(&dev_anchors_px, XSIZE*YSIZE*sizeof(const float));
const float *dev_anchors_py = NULL;
cudaMalloc(&dev_anchors_py, XSIZE*YSIZE*sizeof(const float));
const float *dev_anchors_pz = NULL;
cudaMalloc(&dev_anchors_pz, XSIZE*YSIZE*sizeof(const float));
const float *dev_anchors_dx = NULL;
cudaMalloc(&dev_anchors_dx, XSIZE*YSIZE*sizeof(const float));
const float *dev_anchors_dy = NULL;
cudaMalloc(&dev_anchors_dy, XSIZE*YSIZE*sizeof(const float));
const float *dev_anchors_dz = NULL;
cudaMalloc(&dev_anchors_dz, XSIZE*YSIZE*sizeof(const float));
const float *dev_anchors_ro = NULL;
cudaMalloc(&dev_anchors_ro, XSIZE*YSIZE*sizeof(const float));
float *filtered_box = NULL;
cudaMalloc(&filtered_box, XSIZE*YSIZE*sizeof(float));
float *filtered_score = NULL;
cudaMalloc(&filtered_score, XSIZE*YSIZE*sizeof(float));
int *filtered_dir = NULL;
cudaMalloc(&filtered_dir, XSIZE*YSIZE*sizeof(int));
float *box_for_nms = NULL;
cudaMalloc(&box_for_nms, XSIZE*YSIZE*sizeof(float));
int *filter_count = NULL;
cudaMalloc(&filter_count, XSIZE*YSIZE*sizeof(int));
const float FLOAT_MIN = 1;
const float FLOAT_MAX = 1;
const float score_threshold = 1;
const int NUM_BOX_CORNERS = 1;
const int NUM_OUTPUT_BOX_FEATURE = 1;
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
filter_kernel<<<gridBlock,threadBlock>>>(box_preds,cls_preds,dir_preds,anchor_mask,dev_anchors_px,dev_anchors_py,dev_anchors_pz,dev_anchors_dx,dev_anchors_dy,dev_anchors_dz,dev_anchors_ro,filtered_box,filtered_score,filtered_dir,box_for_nms,filter_count,FLOAT_MIN,FLOAT_MAX,score_threshold,NUM_BOX_CORNERS,NUM_OUTPUT_BOX_FEATURE);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
filter_kernel<<<gridBlock,threadBlock>>>(box_preds,cls_preds,dir_preds,anchor_mask,dev_anchors_px,dev_anchors_py,dev_anchors_pz,dev_anchors_dx,dev_anchors_dy,dev_anchors_dz,dev_anchors_ro,filtered_box,filtered_score,filtered_dir,box_for_nms,filter_count,FLOAT_MIN,FLOAT_MAX,score_threshold,NUM_BOX_CORNERS,NUM_OUTPUT_BOX_FEATURE);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
filter_kernel<<<gridBlock,threadBlock>>>(box_preds,cls_preds,dir_preds,anchor_mask,dev_anchors_px,dev_anchors_py,dev_anchors_pz,dev_anchors_dx,dev_anchors_dy,dev_anchors_dz,dev_anchors_ro,filtered_box,filtered_score,filtered_dir,box_for_nms,filter_count,FLOAT_MIN,FLOAT_MAX,score_threshold,NUM_BOX_CORNERS,NUM_OUTPUT_BOX_FEATURE);
cudaDeviceSynchronize();
}
cudaFree(box_preds);
cudaFree(cls_preds);
cudaFree(dir_preds);
cudaFree(anchor_mask);
cudaFree(dev_anchors_px);
cudaFree(dev_anchors_py);
cudaFree(dev_anchors_pz);
cudaFree(dev_anchors_dx);
cudaFree(dev_anchors_dy);
cudaFree(dev_anchors_dz);
cudaFree(dev_anchors_ro);
cudaFree(filtered_box);
cudaFree(filtered_score);
cudaFree(filtered_dir);
cudaFree(box_for_nms);
cudaFree(filter_count);
}