#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "RoeStep.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int nbrOfGrids = 1;
double *d_u1 = NULL;
cudaMalloc(&d_u1, XSIZE*YSIZE*sizeof(double));
double *d_u2 = NULL;
cudaMalloc(&d_u2, XSIZE*YSIZE*sizeof(double));
double *d_u3 = NULL;
cudaMalloc(&d_u3, XSIZE*YSIZE*sizeof(double));
const double *d_vol = NULL;
cudaMalloc(&d_vol, XSIZE*YSIZE*sizeof(const double));
double *d_f1 = NULL;
cudaMalloc(&d_f1, XSIZE*YSIZE*sizeof(double));
double *d_f2 = NULL;
cudaMalloc(&d_f2, XSIZE*YSIZE*sizeof(double));
double *d_f3 = NULL;
cudaMalloc(&d_f3, XSIZE*YSIZE*sizeof(double));
const double *d_tau = NULL;
cudaMalloc(&d_tau, XSIZE*YSIZE*sizeof(const double));
const double *d_h = NULL;
cudaMalloc(&d_h, XSIZE*YSIZE*sizeof(const double));
const double *d_gama = NULL;
cudaMalloc(&d_gama, XSIZE*YSIZE*sizeof(const double));
double *w1 = NULL;
cudaMalloc(&w1, XSIZE*YSIZE*sizeof(double));
double *w2 = NULL;
cudaMalloc(&w2, XSIZE*YSIZE*sizeof(double));
double *w3 = NULL;
cudaMalloc(&w3, XSIZE*YSIZE*sizeof(double));
double *w4 = NULL;
cudaMalloc(&w4, XSIZE*YSIZE*sizeof(double));
double *fc1 = NULL;
cudaMalloc(&fc1, XSIZE*YSIZE*sizeof(double));
double *fc2 = NULL;
cudaMalloc(&fc2, XSIZE*YSIZE*sizeof(double));
double *fc3 = NULL;
cudaMalloc(&fc3, XSIZE*YSIZE*sizeof(double));
double *fr1 = NULL;
cudaMalloc(&fr1, XSIZE*YSIZE*sizeof(double));
double *fr2 = NULL;
cudaMalloc(&fr2, XSIZE*YSIZE*sizeof(double));
double *fr3 = NULL;
cudaMalloc(&fr3, XSIZE*YSIZE*sizeof(double));
double *fl1 = NULL;
cudaMalloc(&fl1, XSIZE*YSIZE*sizeof(double));
double *fl2 = NULL;
cudaMalloc(&fl2, XSIZE*YSIZE*sizeof(double));
double *fl3 = NULL;
cudaMalloc(&fl3, XSIZE*YSIZE*sizeof(double));
double *fludif1 = NULL;
cudaMalloc(&fludif1, XSIZE*YSIZE*sizeof(double));
double *fludif2 = NULL;
cudaMalloc(&fludif2, XSIZE*YSIZE*sizeof(double));
double *fludif3 = NULL;
cudaMalloc(&fludif3, XSIZE*YSIZE*sizeof(double));
double *rsumr = NULL;
cudaMalloc(&rsumr, XSIZE*YSIZE*sizeof(double));
double *utilde = NULL;
cudaMalloc(&utilde, XSIZE*YSIZE*sizeof(double));
double *htilde = NULL;
cudaMalloc(&htilde, XSIZE*YSIZE*sizeof(double));
double *uvdif = NULL;
cudaMalloc(&uvdif, XSIZE*YSIZE*sizeof(double));
double *absvt = NULL;
cudaMalloc(&absvt, XSIZE*YSIZE*sizeof(double));
double *ssc = NULL;
cudaMalloc(&ssc, XSIZE*YSIZE*sizeof(double));
double *vsc = NULL;
cudaMalloc(&vsc, XSIZE*YSIZE*sizeof(double));
double *eiglam1 = NULL;
cudaMalloc(&eiglam1, XSIZE*YSIZE*sizeof(double));
double *eiglam2 = NULL;
cudaMalloc(&eiglam2, XSIZE*YSIZE*sizeof(double));
double *eiglam3 = NULL;
cudaMalloc(&eiglam3, XSIZE*YSIZE*sizeof(double));
double *sgn1 = NULL;
cudaMalloc(&sgn1, XSIZE*YSIZE*sizeof(double));
double *sgn2 = NULL;
cudaMalloc(&sgn2, XSIZE*YSIZE*sizeof(double));
double *sgn3 = NULL;
cudaMalloc(&sgn3, XSIZE*YSIZE*sizeof(double));
int *isb1 = NULL;
cudaMalloc(&isb1, XSIZE*YSIZE*sizeof(int));
int *isb2 = NULL;
cudaMalloc(&isb2, XSIZE*YSIZE*sizeof(int));
int *isb3 = NULL;
cudaMalloc(&isb3, XSIZE*YSIZE*sizeof(int));
double *a1 = NULL;
cudaMalloc(&a1, XSIZE*YSIZE*sizeof(double));
double *a2 = NULL;
cudaMalloc(&a2, XSIZE*YSIZE*sizeof(double));
double *a3 = NULL;
cudaMalloc(&a3, XSIZE*YSIZE*sizeof(double));
double *ac11 = NULL;
cudaMalloc(&ac11, XSIZE*YSIZE*sizeof(double));
double *ac12 = NULL;
cudaMalloc(&ac12, XSIZE*YSIZE*sizeof(double));
double *ac13 = NULL;
cudaMalloc(&ac13, XSIZE*YSIZE*sizeof(double));
double *ac21 = NULL;
cudaMalloc(&ac21, XSIZE*YSIZE*sizeof(double));
double *ac22 = NULL;
cudaMalloc(&ac22, XSIZE*YSIZE*sizeof(double));
double *ac23 = NULL;
cudaMalloc(&ac23, XSIZE*YSIZE*sizeof(double));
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
RoeStep<<<gridBlock,threadBlock>>>(nbrOfGrids,d_u1,d_u2,d_u3,d_vol,d_f1,d_f2,d_f3,d_tau,d_h,d_gama,w1,w2,w3,w4,fc1,fc2,fc3,fr1,fr2,fr3,fl1,fl2,fl3,fludif1,fludif2,fludif3,rsumr,utilde,htilde,uvdif,absvt,ssc,vsc,eiglam1,eiglam2,eiglam3,sgn1,sgn2,sgn3,isb1,isb2,isb3,a1,a2,a3,ac11,ac12,ac13,ac21,ac22,ac23);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
RoeStep<<<gridBlock,threadBlock>>>(nbrOfGrids,d_u1,d_u2,d_u3,d_vol,d_f1,d_f2,d_f3,d_tau,d_h,d_gama,w1,w2,w3,w4,fc1,fc2,fc3,fr1,fr2,fr3,fl1,fl2,fl3,fludif1,fludif2,fludif3,rsumr,utilde,htilde,uvdif,absvt,ssc,vsc,eiglam1,eiglam2,eiglam3,sgn1,sgn2,sgn3,isb1,isb2,isb3,a1,a2,a3,ac11,ac12,ac13,ac21,ac22,ac23);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
RoeStep<<<gridBlock,threadBlock>>>(nbrOfGrids,d_u1,d_u2,d_u3,d_vol,d_f1,d_f2,d_f3,d_tau,d_h,d_gama,w1,w2,w3,w4,fc1,fc2,fc3,fr1,fr2,fr3,fl1,fl2,fl3,fludif1,fludif2,fludif3,rsumr,utilde,htilde,uvdif,absvt,ssc,vsc,eiglam1,eiglam2,eiglam3,sgn1,sgn2,sgn3,isb1,isb2,isb3,a1,a2,a3,ac11,ac12,ac13,ac21,ac22,ac23);
cudaDeviceSynchronize();
}
cudaFree(d_u1);
cudaFree(d_u2);
cudaFree(d_u3);
cudaFree(d_vol);
cudaFree(d_f1);
cudaFree(d_f2);
cudaFree(d_f3);
cudaFree(d_tau);
cudaFree(d_h);
cudaFree(d_gama);
cudaFree(w1);
cudaFree(w2);
cudaFree(w3);
cudaFree(w4);
cudaFree(fc1);
cudaFree(fc2);
cudaFree(fc3);
cudaFree(fr1);
cudaFree(fr2);
cudaFree(fr3);
cudaFree(fl1);
cudaFree(fl2);
cudaFree(fl3);
cudaFree(fludif1);
cudaFree(fludif2);
cudaFree(fludif3);
cudaFree(rsumr);
cudaFree(utilde);
cudaFree(htilde);
cudaFree(uvdif);
cudaFree(absvt);
cudaFree(ssc);
cudaFree(vsc);
cudaFree(eiglam1);
cudaFree(eiglam2);
cudaFree(eiglam3);
cudaFree(sgn1);
cudaFree(sgn2);
cudaFree(sgn3);
cudaFree(isb1);
cudaFree(isb2);
cudaFree(isb3);
cudaFree(a1);
cudaFree(a2);
cudaFree(a3);
cudaFree(ac11);
cudaFree(ac12);
cudaFree(ac13);
cudaFree(ac21);
cudaFree(ac22);
cudaFree(ac23);
}