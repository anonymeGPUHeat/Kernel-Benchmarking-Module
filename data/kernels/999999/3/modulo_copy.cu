// modulo_kernel.cu
extern "C" __global__ void modulo_copy(
    const float* A,
    float* B,
    int N,
    int m)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (j < N) {
        int idx = j % m;           // modulo operation
        B[j] = A[idx];
    }
}