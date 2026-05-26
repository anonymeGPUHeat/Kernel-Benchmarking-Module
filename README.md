# Running the kernels
Run the runner.sh script (`./runner.sh`) in an environment with pandas and numpy,
e.g. in a nvidia-docker container:

`nvidia-docker run -it --rm -v $(pwd):/workspace nvcr.io/nvidia/pytorch:21.06-py3`

The runner.sh script contains four arguments for our python runner.
1. The device ID of the GPU to use for the runs
2. Timeout threshold in seconds for kernels (will terminate the kernel if this is exceeded) 
3. The maximum matrix size. Decrease this if you run out of memory on your GPU.
4. Any nvcc flags as a string, except for -o (already computed based on device ID).

# Results archive
The results archive are completed runs for a GPU architecture that can be used to compare the performance of different models.

# LS-CAT Dataset stats
### 20 259 kernels

### Up to 7 matrix sizes 
Square matricies with dimensions: 240, 496, 784, 1016, 1232, 1680, 2024

### 20 block sizes 
{8,8},{16,16},{24,24},{32,32},{1,64},{1,128},{1,192},{1,256},{1,320},{1,384},{1,448},{1,512},{1,576},{1,640},{1,704},{1,768},{1,832},{1,896},{1,960},{1,1024}

### 2 836 260 data points (including any N/A results) 
N/A results are dropped at the end of the measurement process.

