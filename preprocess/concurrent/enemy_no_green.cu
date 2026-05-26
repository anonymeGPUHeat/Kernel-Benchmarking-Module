#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <signal.h>

#define CHECK_RT(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "[CUDA Runtime Error] %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// keep_running is set to 0 by the signal handler so the host loop in infinite
// mode can exit cleanly and then write the stop flag to GPU memory.
volatile sig_atomic_t keep_running = 1;

// Signal handler for SIGTERM / SIGINT (sent by the run script via kill).
void signal_handler(int signum) {
    (void)signum;
    keep_running = 0;
}

// 32 MB footprint, pointer chase + scatter writes.
// Two run modes controlled by cycles:
//   cycles == 0 : run until d_stop_flag[0] is set to 1 by the host.
//   cycles  > 0 : run for exactly cycles GPU clock cycles then exit.
__global__ void printSMIDs() {
    if (threadIdx.x == 0) {
        unsigned int smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        printf("[ENEMY] block %d -> SM %u\n", blockIdx.x, smid);
    }
}

__global__ void enemyKernel(unsigned int* d_chase,
                            unsigned int* d_writeback,
                            int size,
                            unsigned long long cycles,
                            int* d_stop_flag) {
    unsigned long long start = clock64();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int num_words = size / sizeof(unsigned int);

    volatile unsigned int* v = (volatile unsigned int*)d_chase;
    volatile unsigned int* w = (volatile unsigned int*)d_writeback;
    int idx = tid % num_words;
    unsigned int sum = 0;

    if (cycles == 0) {
        while (d_stop_flag[0] == 0) {
            unsigned int next = v[idx];
            sum += next;
            int write_idx = (idx + tid * 131) % num_words;
            unsigned int write_val = sum ^ next ^ write_idx;
            w[write_idx] = write_val;
            w[(write_idx + 97) % num_words] = write_val + tid;
            idx = next;
        }
    } else {
        while ((clock64() - start) < cycles) {
            unsigned int next = v[idx];
            sum += next;
            int write_idx = (idx + tid * 131) % num_words;
            unsigned int write_val = sum ^ next ^ write_idx;
            w[write_idx] = write_val;
            w[(write_idx + 97) % num_words] = write_val + tid;
            idx = next;
        }
    }

    if (tid == 0) {
        d_writeback[0] = sum;
    }
}

int main(int argc, char** argv) {
    unsigned long long cycles = (argc > 1) ? atoll(argv[1]) : 0; // 0 = infinite

    if (argc > 2) {
        printf("[ENEMY] Ignoring argument 2 (green context mode is disabled)\n");
    }

    if (cycles == 0) {
        printf("[ENEMY] Starting in INFINITE mode (run until killed)\n");
    } else {
        printf("[ENEMY] Starting for %llu cycles\n", cycles);
    }

    signal(SIGTERM, signal_handler);
    signal(SIGINT, signal_handler);

    int devIdx = 0;
    CHECK_RT(cudaSetDevice(devIdx));

    int totalSMs;
    CHECK_RT(cudaDeviceGetAttribute(&totalSMs, cudaDevAttrMultiProcessorCount, devIdx));

    int size = 32 * 1024 * 1024;
    unsigned int* d_chase;
    unsigned int* d_writeback;
    int* d_stop_flag;

    CHECK_RT(cudaMalloc(&d_chase, size));
    CHECK_RT(cudaMalloc(&d_writeback, size));
    CHECK_RT(cudaMalloc(&d_stop_flag, sizeof(int)));

    int h_stop_flag = 0;
    CHECK_RT(cudaMemcpy(d_stop_flag, &h_stop_flag, sizeof(int), cudaMemcpyHostToDevice));

    unsigned int* h_chase = (unsigned int*)malloc(size);
    if (!h_chase) {
        fprintf(stderr, "[ENEMY] Host allocation failed\n");
        CHECK_RT(cudaFree(d_chase));
        CHECK_RT(cudaFree(d_writeback));
        CHECK_RT(cudaFree(d_stop_flag));
        return EXIT_FAILURE;
    }

    int num_words = size / sizeof(unsigned int);
    for (int i = 0; i < num_words; i++) {
        h_chase[i] = ((unsigned long long)i * 1234567) % num_words;
    }

    CHECK_RT(cudaMemcpy(d_chase, h_chase, size, cudaMemcpyHostToDevice));
    free(h_chase);

    CHECK_RT(cudaMemset(d_writeback, 0, size));

    printf("[ENEMY] No green context - using all %d SMs\n", totalSMs);
    printf("[ENEMY] Running... (PID: %d)\n", getpid());
    // printSMIDs<<<32, 1>>>();
    // CHECK_RT(cudaDeviceSynchronize());
    enemyKernel<<<32, 1024>>>(d_chase, d_writeback, size, cycles, d_stop_flag);
    CHECK_RT(cudaGetLastError());

    if (cycles == 0) {
        while (keep_running) {
            sleep(1);
        }
        printf("[ENEMY] Stop signal received, terminating kernel...\n");
        h_stop_flag = 1;
        CHECK_RT(cudaMemcpy(d_stop_flag, &h_stop_flag, sizeof(int), cudaMemcpyHostToDevice));
    }

    CHECK_RT(cudaDeviceSynchronize());
    printf("[ENEMY] Completed\n");

    CHECK_RT(cudaFree(d_chase));
    CHECK_RT(cudaFree(d_writeback));
    CHECK_RT(cudaFree(d_stop_flag));
    return 0;
}
