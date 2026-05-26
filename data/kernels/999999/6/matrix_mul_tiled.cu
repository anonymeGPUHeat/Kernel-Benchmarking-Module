// matrix_mul_tiled.cu — Block-size-agnostic tiled matrix multiplication
// Uses dynamic shared memory so any (BLOCKX, BLOCKY) from the driver works.
// Assumes square tiles where BLOCKX == BLOCKY. For non-square blocks the
// inner-product dimension uses blockDim.x.

extern "C" __global__ void matrix_mul_tiled(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M,   // rows of A and C
    int N,   // cols of B and C
    int K)   // cols of A == rows of B
{
    // Dynamic shared memory layout:
    //   [0 .. BX*BY)        → tileA[BY][BX]
    //   [BX*BY .. 2*BX*BY)  → tileB[BY][BX]
    extern __shared__ float smem[];
    const int BX = blockDim.x;
    const int BY = blockDim.y;
    float* tileA = smem;
    float* tileB = smem + BX * BY;

    const int row = blockIdx.y * BY + threadIdx.y;
    const int col = blockIdx.x * BX + threadIdx.x;
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;

    float sum = 0.0f;

    // Number of tiles along K dimension
    const int nTiles = (K + BX - 1) / BX;

    for (int t = 0; t < nTiles; ++t) {

        // Each thread loads one element of tileA: A[row][t*BX + tx]
        int kA = t * BX + tx;
        tileA[ty * BX + tx] = (row < M && kA < K) ? A[row * K + kA] : 0.0f;

        // Each thread loads one element of tileB: B[t*BY + ty][col]
        int kB = t * BY + ty;
        tileB[ty * BX + tx] = (kB < K && col < N) ? B[kB * N + col] : 0.0f;

        __syncthreads();

        // Accumulate partial dot product for this tile
        #pragma unroll 8
        for (int i = 0; i < BX; ++i)
            sum += tileA[ty * BX + i] * tileB[i * BX + tx];

        __syncthreads();
    }

    // Write output
    if (row < M && col < N)
        C[row * N + col] = sum;
}