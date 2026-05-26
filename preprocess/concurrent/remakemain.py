import pandas as pd
from pathlib import Path
import ast
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from preprocess.concurrent.mainfilev3 import main_skeleton
except ImportError:
    from concurrent.mainfilev3 import main_skeleton

def remake_main(path: str, variables: str, function_name: str,
                matrix_len: int = None, use_green_context: bool = False):
    """Generate main.cu for a kernel under test.
 
    Args:
        path:               Directory where main.cu will be written.
        variables:          String repr of the kernel's argument list (ast.literal_eval'd).
        function_name:      CUDA kernel function name.
        matrix_len:         How many matrix sizes to include (None = all).
        use_green_context:  When True, the generated main.cu wraps all kernel
                            launches in a green context restricted to the victim
                            SM slice (6 SMs on an 8-SM Orin). Set this to True
                            for contention-mode profiling runs.
    """
    variables  = ast.literal_eval(variables)
    main_body  = main_skeleton(matrix_len=matrix_len,
                               use_green_context=use_green_context)
    main_body.add_variables(function_name, variables)
    main_body.change_function(function_name)
    main_body.add_includes([f'#include "{function_name}.cu"'])
    main_body.save_main(path)
 

 
def find_value_for_list(in_var: str, checklist, exact):
    if exact:
        return in_var.lower() in checklist
    for l in checklist:
        if in_var.lower().find(l) != -1:
            return True
    return False
 
 
def find_value(in_var: str):
    in_var = in_var.split()[1]
    in_var_lower = in_var.lower()
 
    if (in_var.endswith('X') or 'SizeX' in in_var or 'sizeX' in in_var or
            in_var.endswith('_x') or in_var.endswith('_X')):
        return "XSIZE"
    elif (in_var.endswith('Y') or 'SizeY' in in_var or 'sizeY' in in_var or
          in_var.endswith('_y') or in_var.endswith('_Y')):
        return "YSIZE"
 
    sizes_c      = ["size"]
    sizes_e      = ["n"]
    width_c      = ["width"]
    width_e      = ["w", "rows", "n_a", "ixsize"]
    height_c     = ["height", "iysize"]
    height_e     = ["h", "cols", "n_b"]
    irrelevant_c = ["pitch", "batch", "stride", "spatial", "filter", "scale",
                    "alpha", "beta", "depth", "radius", "offset"]
    irrelevant_e = ["a", "b", "c", "d3", "d2", "d1", "m", "dim", "seed",
                    "value", "pad", "pix", "npix", "max", "index", "idx"]
 
    if find_value_for_list(in_var, width_c,      False): return "XSIZE"
    if find_value_for_list(in_var, width_e,      True):  return "XSIZE"
    if find_value_for_list(in_var, height_c,     False): return "YSIZE"
    if find_value_for_list(in_var, height_e,     True):  return "YSIZE"
    if find_value_for_list(in_var, sizes_e,      True):  return "XSIZE*YSIZE"
    if find_value_for_list(in_var, sizes_c,      False): return "XSIZE*YSIZE"
    if find_value_for_list(in_var, irrelevant_c, False): return "2"
    if find_value_for_list(in_var, irrelevant_e, True):  return "2"
    return "1"
 
 
def edit_values(path: str, device_id):
    a_file = None
    out    = []
    try:
        a_file = open(path, "r")
        for line in a_file:
            out.append(line.strip())
        a_file.close()
    except UnicodeDecodeError:
        a_file = open(path, "r", encoding="latin1")
        for line in a_file:
            out.append(line.strip())
        a_file.close()
 
    # Lines that must never be rewritten (guards from original)
    _skip_tokens = [
        "for", "while", "auto", "blocks_", "matrices_", "strtol", "argv",
        "cudaError_t", "cudaGetLastError", "if", "cudaSuccess",
        # Green context — Driver API symbols
        "CHECK_CU", "CHECK_RT", "CUdevice", "CUdevResource", "CUgreenCtx",
        "CUstream", "cuDevice", "cuDeviceGet", "cuDeviceGetDevResource",
        "cuDevSmResourceSplitByCount", "cuDevResourceGenerateDesc",
        "cuGreenCtxCreate", "cuGreenCtxStreamCreate", "cuGreenCtxGetDevResource",
        "verify.sm", "nbGroups", "victimGCtx", "victimStream",
        "cuStreamDestroy", "cuGreenCtxDestroy",
        # Macro internals
        "CUresult", "cudaError_t", "cuGetErrorName", "cuGetErrorString",
        "fprintf", "exit(", "EXIT_FAILURE",
        # Device index — must never be inferred, handled explicitly below
        "devIdx", "cudaSetDevice",
    ]
 
    inside_define = False 
 
    for c in range(len(out)):
        line = out[c]
        if inside_define:
            inside_define = line.endswith("\\")
            continue
 
        if line.startswith("#define"):
            inside_define = line.endswith("\\")
            continue
 
        if line.startswith("//") or line.startswith("#"):
            continue

        if (line.find("=") != -1
                and not any(tok in line for tok in _skip_tokens)):
            if line.split("=")[0].find("*") == -1:
                left   = line.split("=")[0]
                out[c] = left + "= " + find_value(left) + ";"

    fs = open(path, "w")
    fs.write("\n".join(out))
    fs.close()
 
 
 
def main(data_path: str = "./data", device_id: int = 0,
         use_green_context: bool = False):
    data_path = Path(data_path)
    csv_in    = data_path / "kernel_list_with_ptx.csv"
    if not csv_in.exists():
        print(f"[ERROR] kernel_list.csv not found")
        sys.exit(1)
    df = pd.read_csv(csv_in, low_memory=False)
    print(f"[INFO] Loaded {len(df)} kernels")
    generated = failed = 0
 
    for idx, row in df.iterrows():
        repo       = str(row['Repo'])
        under      = str(row['underdirectory'])
        func       = str(row['function'])
        kernel_dir = data_path / 'kernels' / repo / under
        mainfile   = kernel_dir / 'main.cu'
        print(f"[{idx+1}/{len(df)}] Generating main.cu for {func}...", end=" ")
        try:
            remake_main(str(kernel_dir), row['variables'], func,
                        use_green_context=use_green_context)
            edit_values(str(mainfile), device_id)
            generated += 1
            print("OK")
        except Exception as e:
            failed += 1
            print(f"FAILED: {e}")
 
    print(f"\n[SUMMARY]  Total: {len(df)}  Generated: {generated}  Failed: {failed}")
 
 
if __name__ == '__main__':
    data_path         = sys.argv[1] if len(sys.argv) > 1 else './data'
    device_id         = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    use_green_context = (sys.argv[3].lower() == 'true') if len(sys.argv) > 3 else False
    main(data_path, device_id, use_green_context)