class main_skeleton():
    def __init__(self, matrix_len=None):
        super().__init__()
        try:
            from preprocess.config import MATRIX_SIZES, BLOCK_CONFIGS, NUM_WARMUP_RUNS, NUM_PROFILED_RUNS
        except ImportError:
            from config import MATRIX_SIZES, BLOCK_CONFIGS, NUM_WARMUP_RUNS, NUM_PROFILED_RUNS
        
        self.num_warmup = NUM_WARMUP_RUNS
        self.num_profiled = NUM_PROFILED_RUNS
        
        #use matrix_len if provided, otherwise use all matrices
        num_matrices = matrix_len if matrix_len is not None else len(MATRIX_SIZES)
        
        self.includes=["#include <stdbool.h>",
                "#include <stdio.h>",
                "#include <string.h>",
                "#include <curand_kernel.h>",
                "#include <stdlib.h>",
                "#include <cuda.h>",
                "#include <cuda_profiler_api.h>"
                ]

        matrices_str = ",".join([f"{{{m[0]},{m[1]}}}" for m in MATRIX_SIZES[:num_matrices]])
        blocks_str = ",".join([f"{{{b[0]},{b[1]}}}" for b in BLOCK_CONFIGS])
        
        self.statics=[
                "#include<iostream>",
                "using namespace std;",
                f"int matrices_[{num_matrices}][2] = {{{matrices_str}}};",
                f"int blocks_[{len(BLOCK_CONFIGS)}][2] = {{{blocks_str}}};"]  
        self.main = ["int main(int argc, char **argv) {","cudaSetDevice(0); ",
                "char* p; int matrix_start = (argc > 1) ? strtol(argv[1], &p, 10) : 0;",
                "int matrix_end = (argc > 2) ? strtol(argv[2], &p, 10) : " + str(num_matrices) + ";",
                f"for(int matrix_idx=matrix_start; matrix_idx<matrix_end; matrix_idx++){{",
                f"for(int block_idx=0; block_idx<{len(BLOCK_CONFIGS)}; block_idx++){{",
                "int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];"]
        
        self.variables = []
        self.thread_dims = ["int iXSIZE=XSIZE;","int iYSIZE=YSIZE;","while(iXSIZE%BLOCKX!=0)","{","iXSIZE++;","}","while(iYSIZE%BLOCKY!=0)","{"," iYSIZE++;","}","dim3 gridBlock(iXSIZE/BLOCKX, iYSIZE/BLOCKY);","dim3 threadBlock(BLOCKX, BLOCKY);"]
        self.warmup_calls = []
        self.profiled_calls = []
        self.end = ["}","}","}"]  # Close block loop, matrix loop, and main
        self.variable_names = []
        self.pointer_names = []

    def change_function(self,function_name:str):
        variables=",".join(self.variable_names)
        # Declare error variable once at block scope
        error_check = []
        error_check.append("cudaError_t err;")

        # Warmup runs (not profiled)
        if self.num_warmup > 0:
            self.warmup_calls.append("cudaFree(0);")
            self.warmup_calls.append(function_name+"<<<gridBlock,threadBlock>>>("+variables+");")
            self.warmup_calls.append("err = cudaGetLastError();")
            # Print the error AND which block config crashed, then exit.
            # Illegal memory access is a sticky error — the ONLY recovery is cudaDeviceReset(),
            # which kills NCU's profiling context. So we must exit and let NCU flush whatever
            # profiled launches it already captured from earlier (working) block configs.
            self.warmup_calls.append("if (err != cudaSuccess) { printf(\"[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\\\n\", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }")
            self.warmup_calls.append("cudaDeviceSynchronize();")
            if self.num_warmup > 1:
                self.warmup_calls.append(f"for (int loop_counter = 0; loop_counter < {self.num_warmup-1}; ++loop_counter) {{")
                self.warmup_calls.append(function_name+"<<<gridBlock,threadBlock>>>("+variables+");")
                self.warmup_calls.append("err = cudaGetLastError();")
                self.warmup_calls.append("if (err != cudaSuccess) { printf(\"[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\\\n\", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }")
                self.warmup_calls.append("cudaDeviceSynchronize();")
                self.warmup_calls.append("}")
        # Profiled runs - wrapped with profiler API
        self.profiled_calls.append("cudaProfilerStart();")
        self.profiled_calls.append(f"for (int loop_counter = 0; loop_counter < {self.num_profiled}; loop_counter++) {{")
        self.profiled_calls.append(function_name+"<<<gridBlock,threadBlock>>>("+variables+");")
        self.profiled_calls.append("err = cudaGetLastError();")
        self.profiled_calls.append("if (err != cudaSuccess) { printf(\"[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\\\n\", BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); cudaProfilerStop(); return 1; }")
        self.profiled_calls.append("cudaDeviceSynchronize();")
        self.profiled_calls.append("}")
        self.profiled_calls.append("cudaProfilerStop();")

        # Prepend error_check to warmup_calls
        self.warmup_calls = error_check + self.warmup_calls



    def add_variables(self,function_name:str, variables:list):
        for var in variables:
            v=var[0]
            # Strip const/volatile qualifiers to avoid cudaFree() errors
            v_clean = v.replace('const ', '').replace('volatile ', '').strip()
            
            if v_clean.find('*')!=-1:
                self.variables.append(v_clean+var[1]+" = NULL;")
                self.variable_names.append(var[1])
                self.pointer_names.append(var[1])
                #extract type name (e.g., "float" from "float *")
                type_name = v_clean.replace('*', '').strip()
                self.variables.append(f"cudaMalloc(&{var[1]}, XSIZE*YSIZE*sizeof({type_name}));")
            else:
                self.variable_names.append(var[1])
                self.variables.append(v_clean+" "+var[1]+" = XSIZE*YSIZE;")


    def add_includes(self, includes:list):
        self.includes+=includes

    def save_main(self,loc:str):
        cleanup = [f"cudaFree({ptr});" for ptr in self.pointer_names] 
        # Single executable per block config: allocate -> warmup -> profiled -> free
        total = (self.includes + self.statics + self.main + 
                 self.variables + self.thread_dims + 
                 self.warmup_calls + 
                 self.profiled_calls + 
                 cleanup + 
                 self.end)
        f=open(loc+"/"+'main.cu','w')
        s1='\n'.join(total)
        f.write(s1)
        f.close()
