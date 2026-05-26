class main_skeleton():
    def __init__(self, matrix_len=None, use_green_context=False):
        super().__init__()
        try:
            from preprocess.config import MATRIX_SIZES, BLOCK_CONFIGS, NUM_WARMUP_RUNS, NUM_PROFILED_RUNS, SM_SPLIT_MIN_COUNT
        except ImportError:
            from config import MATRIX_SIZES, BLOCK_CONFIGS, NUM_WARMUP_RUNS, NUM_PROFILED_RUNS, SM_SPLIT_MIN_COUNT

        self.num_warmup = NUM_WARMUP_RUNS
        self.num_profiled = NUM_PROFILED_RUNS
        self.use_green_context = use_green_context
        self.sm_split_min_count = SM_SPLIT_MIN_COUNT

        num_matrices = matrix_len if matrix_len is not None else len(MATRIX_SIZES)

        self.includes = [
            "#include <stdbool.h>",
            "#include <stdio.h>",
            "#include <string.h>",
            "#include <curand_kernel.h>",
            "#include <stdlib.h>",
            "#include <cuda.h>",
            "#include <cuda_profiler_api.h>"
        ]

        if use_green_context:
            self.includes.append("#include <cuda_runtime.h>")

        matrices_str = ",".join([f"{{{m[0]},{m[1]}}}" for m in MATRIX_SIZES[:num_matrices]])
        blocks_str   = ",".join([f"{{{b[0]},{b[1]}}}" for b in BLOCK_CONFIGS])

        self.statics = [
            "#include<iostream>",
            "using namespace std;",
            f"int matrices_[{num_matrices}][2] = {{{matrices_str}}};",
            f"int blocks_[{len(BLOCK_CONFIGS)}][2] = {{{blocks_str}}};"
        ]

        if use_green_context:
            CHECK_CU_MACRO = (
                "#define CHECK_CU(call) do { \\\n"
                "    CUresult _err = (call); \\\n"
                "    if (_err != CUDA_SUCCESS) { \\\n"
                "        const char *_n, *_s; \\\n"
                "        cuGetErrorName(_err, &_n); \\\n"
                "        cuGetErrorString(_err, &_s); \\\n"
                '        fprintf(stderr, "[CU ERROR] %s: %s at %s:%d\\n", _n, _s, __FILE__, __LINE__); \\\n'
                "        exit(EXIT_FAILURE); \\\n"
                "    } \\\n"
                "} while(0)"
            )
            CHECK_RT_MACRO = (
                "#define CHECK_RT(call) do { \\\n"
                "    cudaError_t _err = (call); \\\n"
                "    if (_err != cudaSuccess) { \\\n"
                '        fprintf(stderr, "[RT ERROR] %s at %s:%d\\n", cudaGetErrorString(_err), __FILE__, __LINE__); \\\n'
                "        exit(EXIT_FAILURE); \\\n"
                "    } \\\n"
                "} while(0)"
            )
            self.statics += [
                "",
                "// Driver API error checking — used by green context setup",
                CHECK_CU_MACRO,
                "",
                CHECK_RT_MACRO,
            ]

        self.main = [
            "int main(int argc, char **argv) {",
            "int devIdx = 0; // CUDA device index — always 0 on single-GPU systems",
            "cudaSetDevice(0);",
            "char* p;",
            "int matrix_start = (argc > 1) ? strtol(argv[1], &p, 10) : 0;",
            f"int matrix_end   = (argc > 2) ? strtol(argv[2], &p, 10) : {num_matrices};",
        ]

        if use_green_context:
            self.main += [
                "",
                "// --- Green context: one-time device-level setup ---",
                "CUdevice cuDevice;",
                "CHECK_CU(cuDeviceGet(&cuDevice, devIdx));",
                "CUdevResource fullSMs;",
                "CHECK_CU(cuDeviceGetDevResource(cuDevice, &fullSMs, CU_DEV_RESOURCE_TYPE_SM));",
                "// Split: minCount=SM_SPLIT_MIN_COUNT → victim gets the larger slice (6 SMs on",
                "// an 8-SM Orin), remainder (2 SMs) is reserved for the enemy process.",
                "CUdevResource victimSlice, enemySlice;",
                "unsigned int nbGroups = 1;",
                f"CHECK_CU(cuDevSmResourceSplitByCount(&victimSlice, &nbGroups, &fullSMs, &enemySlice, 0, {SM_SPLIT_MIN_COUNT}));",
                "CUdevResourceDesc descVictim;",
                "CHECK_CU(cuDevResourceGenerateDesc(&descVictim, &victimSlice, 1));",
                "CUgreenCtx victimGCtx;",
                "CHECK_CU(cuGreenCtxCreate(&victimGCtx, descVictim, cuDevice, CU_GREEN_CTX_DEFAULT_STREAM));",
                "CUstream victimStream;",
                "CHECK_CU(cuGreenCtxStreamCreate(&victimStream, victimGCtx, CU_STREAM_NON_BLOCKING, 0));",
                "// Verify the driver gave us the expected slice",
                "CUdevResource verify;",
                "CHECK_CU(cuGreenCtxGetDevResource(victimGCtx, &verify, CU_DEV_RESOURCE_TYPE_SM));",
                "printf(\"[VICTIM] Green context active — %u SMs assigned\\n\", verify.sm.smCount);",
                "",
            ]

        self.main += [
            f"for(int matrix_idx=matrix_start; matrix_idx<matrix_end; matrix_idx++){{",
            f"for(int block_idx=0; block_idx<{len(BLOCK_CONFIGS)}; block_idx++){{",
            "int XSIZE=matrices_[matrix_idx][0], YSIZE=matrices_[matrix_idx][1];",
            "int BLOCKX=blocks_[block_idx][0],   BLOCKY=blocks_[block_idx][1];",
        ]

        self.variables = []
        self.thread_dims = [
            "int iXSIZE = XSIZE;",
            "int iYSIZE = YSIZE;",
            "while(iXSIZE % BLOCKX != 0) { iXSIZE++; }",
            "while(iYSIZE % BLOCKY != 0) { iYSIZE++; }",
            "dim3 gridBlock(iXSIZE/BLOCKX, iYSIZE/BLOCKY);",
            "dim3 threadBlock(BLOCKX, BLOCKY);",
        ]

        self.warmup_calls   = []
        self.profiled_calls = []
        self.end            = []  
        self.variable_names = []
        self.pointer_names  = []

    def _launch(self, function_name, variables_str, stream=None):
        if stream:
            return f"{function_name}<<<gridBlock,threadBlock,0,{stream}>>>({variables_str});"
        return f"{function_name}<<<gridBlock,threadBlock>>>({variables_str});"

    def change_function(self, function_name: str):
        variables = ",".join(self.variable_names)
        stream    = "victimStream" if self.use_green_context else None

        error_check = ["cudaError_t err;"]
        if self.num_warmup > 0:
            self.warmup_calls.append("cudaFree(0);")
            self.warmup_calls.append(self._launch(function_name, variables, stream))
            self.warmup_calls.append("err = cudaGetLastError();")
            self.warmup_calls.append(
                "if (err != cudaSuccess) { "
                "printf(\"[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\\\n\","
                " BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }"
            )
            if self.use_green_context:
                self.warmup_calls.append("cudaStreamSynchronize(victimStream);")
            else:
                self.warmup_calls.append("cudaDeviceSynchronize();")

            if self.num_warmup > 1:
                self.warmup_calls.append(f"for (int loop_counter = 0; loop_counter < {self.num_warmup-1}; ++loop_counter) {{")
                self.warmup_calls.append(self._launch(function_name, variables, stream))
                self.warmup_calls.append("err = cudaGetLastError();")
                self.warmup_calls.append(
                    "if (err != cudaSuccess) { "
                    "printf(\"[CUDA ERROR] Warmup launch failed (block %dx%d, matrix %dx%d): %s\\\\n\","
                    " BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err)); return 1; }"
                )
                if self.use_green_context:
                    self.warmup_calls.append("cudaStreamSynchronize(victimStream);")
                else:
                    self.warmup_calls.append("cudaDeviceSynchronize();")
                self.warmup_calls.append("}")

        self.profiled_calls.append("cudaProfilerStart();")
        self.profiled_calls.append(f"for (int loop_counter = 0; loop_counter < {self.num_profiled}; loop_counter++) {{")
        self.profiled_calls.append(self._launch(function_name, variables, stream))
        self.profiled_calls.append("err = cudaGetLastError();")
        self.profiled_calls.append(
            "if (err != cudaSuccess) { "
            "printf(\"[CUDA ERROR] Profiled launch failed (block %dx%d, matrix %dx%d): %s\\\\n\","
            " BLOCKX, BLOCKY, XSIZE, YSIZE, cudaGetErrorString(err));"
            " cudaProfilerStop(); return 1; }"
        )
        if self.use_green_context:
            self.profiled_calls.append("cudaStreamSynchronize(victimStream);")
        else:
            self.profiled_calls.append("cudaDeviceSynchronize();")
        self.profiled_calls.append("}")
        self.profiled_calls.append("cudaProfilerStop();")

        self.warmup_calls = error_check + self.warmup_calls

    def add_variables(self, function_name: str, variables: list):
        for var in variables:
            v = var[0]
            v_clean = v.replace('const ', '').replace('volatile ', '').strip()

            if v_clean.find('*') != -1:
                self.variables.append(v_clean + var[1] + " = NULL;")
                self.variable_names.append(var[1])
                self.pointer_names.append(var[1])
                type_name = v_clean.replace('*', '').strip()
                self.variables.append(f"cudaMalloc(&{var[1]}, XSIZE*YSIZE*sizeof({type_name}));")
            else:
                self.variable_names.append(var[1])
                self.variables.append(v_clean + " " + var[1] + " = XSIZE*YSIZE;")

    def add_includes(self, includes: list):
        self.includes += includes

    def save_main(self, loc: str):
        cleanup = [f"cudaFree({ptr});" for ptr in self.pointer_names]
        loop_close = ["}", "}"]  

        green_teardown = []
        if self.use_green_context:
            green_teardown = [
                "",
                "// --- Green context teardown ---",
                "CHECK_CU(cuStreamDestroy(victimStream));",
                "CHECK_CU(cuGreenCtxDestroy(victimGCtx));",
            ]

        main_close = ["}"] 

        total = (
            self.includes
            + self.statics
            + self.main
            + self.variables
            + self.thread_dims
            + self.warmup_calls
            + self.profiled_calls
            + cleanup
            + loop_close
            + green_teardown
            + main_close
        )

        f  = open(loc + "/" + "main.cu", "w")
        s1 = "\n".join(total)
        f.write(s1)
        f.close()