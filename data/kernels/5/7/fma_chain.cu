__global__ void fma_chain(float* out, const float* in, int N)
{
    int threads_per_block = blockDim.x * blockDim.y;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int i = blockIdx.x * threads_per_block + tid;
    if (i >= N) return;

    float x = in[i];

    float a = x;
    float b = x + 1.0f;
    float c = x + 2.0f;

    for (int k = 0; k < 20; k++) {
        a = a * b + c;
        b = b * c + a;
        c = c * a + b;
    }

    out[i] = a + b + c;
}