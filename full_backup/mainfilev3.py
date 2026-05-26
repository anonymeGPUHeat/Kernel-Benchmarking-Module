class main_skeleton():
    def __init__(self):
        super().__init__()
        self.includes=["#include <stdbool.h>",
                "#include <stdio.h>",
                "#include <string.h>",
                "#include <curand_kernel.h>",
                "#include <stdlib.h>",
                "#include <cuda.h>"
                ]

        self.statics=[
                "#include<iostream>",
                "using namespace std;",
                "int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};",
                "int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};" ]
        self.main = ["int main(int argc, char **argv) {","cudaSetDevice(0); ",
                "char* p;int matrix_idx=strtol(argv[1], &p, 10);",
                "int block_idx=strtol(argv[2], &p, 10);",
                "int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];"]
        
        self.variables = []
        self.thread_dims = ["int iXSIZE=XSIZE;","int iYSIZE=YSIZE;","while(iXSIZE%BLOCKX!=0)","{","iXSIZE++;","}","while(iYSIZE%BLOCKY!=0)","{"," iYSIZE++;","}","dim3 gridBlock(iXSIZE/BLOCKX, iYSIZE/BLOCKY);","dim3 threadBlock(BLOCKX, BLOCKY);"]
        self.warmup_calls = []
        self.profiled_calls = []
        self.end = ["}"]
        self.variable_names = []
        self.pointer_names = []

    def change_function(self,function_name:str):
        variables=",".join(self.variable_names)
        # Warmup: 3 runs
        self.warmup_calls.append("cudaFree(0);")
        self.warmup_calls.append(function_name+"<<<gridBlock,threadBlock>>>("+variables+");")
        self.warmup_calls.append("cudaDeviceSynchronize();")
        self.warmup_calls.append("for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {")
        self.warmup_calls.append(function_name+"<<<gridBlock,threadBlock>>>("+variables+");")
        self.warmup_calls.append("cudaDeviceSynchronize();")
        self.warmup_calls.append("}")
        # Profiled: 4 runs (NCU will skip first 3 with --launch-skip 3)
        self.profiled_calls.append("for (int loop_counter = 0; loop_counter < 15; loop_counter++) {")
        self.profiled_calls.append(function_name+"<<<gridBlock,threadBlock>>>("+variables+");")
        self.profiled_calls.append("cudaDeviceSynchronize();")
        self.profiled_calls.append("}")



    def add_variables(self,function_name:str, variables:list):
        for var in variables:
            v=var[0]
            if v.find('*')!=-1:
                self.variables.append(v+var[1]+" = NULL;")
                self.variable_names.append(var[1])
                self.pointer_names.append(var[1])
                #extract type name (e.g., "float" from "float *")
                type_name = v.replace('*', '').strip()
                self.variables.append(f"cudaMalloc(&{var[1]}, XSIZE*YSIZE*sizeof({type_name}));")
            else:
                self.variable_names.append(var[1])
                self.variables.append(v+" "+var[1]+" = XSIZE*YSIZE;")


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
