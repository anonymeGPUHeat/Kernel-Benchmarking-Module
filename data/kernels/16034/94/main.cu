#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "vec_computePSF_phaseNManywithOil_f.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int n = XSIZE*YSIZE;
int sizePart = XSIZE*YSIZE;
int sizeTot = XSIZE*YSIZE;
float *kx = NULL;
cudaMalloc(&kx, XSIZE*YSIZE*sizeof(float));
float *ky = NULL;
cudaMalloc(&ky, XSIZE*YSIZE*sizeof(float));
float *kz = NULL;
cudaMalloc(&kz, XSIZE*YSIZE*sizeof(float));
float *kz_is_imag = NULL;
cudaMalloc(&kz_is_imag, XSIZE*YSIZE*sizeof(float));
float *kz_oil = NULL;
cudaMalloc(&kz_oil, XSIZE*YSIZE*sizeof(float));
float *kz_oil_is_imag = NULL;
cudaMalloc(&kz_oil_is_imag, XSIZE*YSIZE*sizeof(float));
float *pupil = NULL;
cudaMalloc(&pupil, XSIZE*YSIZE*sizeof(float));
float *phase = NULL;
cudaMalloc(&phase, XSIZE*YSIZE*sizeof(float));
float *position = NULL;
cudaMalloc(&position, XSIZE*YSIZE*sizeof(float));
int *sparseIndexEvenDisk = NULL;
cudaMalloc(&sparseIndexEvenDisk, XSIZE*YSIZE*sizeof(int));
int *sparseIndexOddDisk = NULL;
cudaMalloc(&sparseIndexOddDisk, XSIZE*YSIZE*sizeof(int));
float *fft = NULL;
cudaMalloc(&fft, XSIZE*YSIZE*sizeof(float));
int many = 1;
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
vec_computePSF_phaseNManywithOil_f<<<gridBlock,threadBlock>>>(n,sizePart,sizeTot,kx,ky,kz,kz_is_imag,kz_oil,kz_oil_is_imag,pupil,phase,position,sparseIndexEvenDisk,sparseIndexOddDisk,fft,many);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
vec_computePSF_phaseNManywithOil_f<<<gridBlock,threadBlock>>>(n,sizePart,sizeTot,kx,ky,kz,kz_is_imag,kz_oil,kz_oil_is_imag,pupil,phase,position,sparseIndexEvenDisk,sparseIndexOddDisk,fft,many);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
vec_computePSF_phaseNManywithOil_f<<<gridBlock,threadBlock>>>(n,sizePart,sizeTot,kx,ky,kz,kz_is_imag,kz_oil,kz_oil_is_imag,pupil,phase,position,sparseIndexEvenDisk,sparseIndexOddDisk,fft,many);
cudaDeviceSynchronize();
}
cudaFree(kx);
cudaFree(ky);
cudaFree(kz);
cudaFree(kz_is_imag);
cudaFree(kz_oil);
cudaFree(kz_oil_is_imag);
cudaFree(pupil);
cudaFree(phase);
cudaFree(position);
cudaFree(sparseIndexEvenDisk);
cudaFree(sparseIndexOddDisk);
cudaFree(fft);
}