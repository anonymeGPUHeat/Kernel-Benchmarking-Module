import pandas as pd
from pathlib import Path
from mainfilev3 import main_skeleton
import ast
import sys

def remake_main(path: str, variables: str, function_name: str, matrix_len: int = None):
    variables = ast.literal_eval(variables)
    main_body = main_skeleton(matrix_len=matrix_len)
    main_body.add_variables(function_name, variables)
    main_body.change_function(function_name)
    main_body.add_includes(['#include "'+function_name+'.cu"'])
    main_body.save_main(path)

def find_value_for_list(in_var:str, checklist, exact):
    if exact:
        if in_var.lower() in checklist:
            return True
        else:
            return False
    else:
        for l in checklist:
            if in_var.lower().find(l) != -1:
                return True
        return False

def find_value(in_var:str):
    in_var = in_var.split()[1]
    in_var_lower = in_var.lower()
    
    # Check for explicit X/Y dimension indicators (capital X/Y or SizeX/SizeY patterns)
    # Avoid catching words that just happen to end in 'x' like 'npix', 'max', etc.
    if (in_var.endswith('X') or 'SizeX' in in_var or 'sizeX' in in_var or 
        in_var.endswith('_x') or in_var.endswith('_X')):
        return "XSIZE"
    elif (in_var.endswith('Y') or 'SizeY' in in_var or 'sizeY' in in_var or 
          in_var.endswith('_y') or in_var.endswith('_Y')):
        return "YSIZE"
    
    sizes_c = ["size"]
    sizes_e = ["n"]
    width_c = ["width"]
    width_e = ["w", "rows", "n_a", "ixsize"]
    height_c = ["height", "iysize"]
    height_e = ["h", "cols", "n_b"]
    irrelevant_c = ["pitch", "batch", "stride", "spatial", "filter", "scale", "alpha", "beta", "depth", "radius", "offset"]
    irrelevant_e = ["a", "b", "c", "d3", "d2", "d1", "m", "dim", "seed", "value", "pad", "pix", "npix", "max", "index", "idx"]

    if find_value_for_list(in_var, width_c, False):
        return "XSIZE"
    elif find_value_for_list(in_var, width_e, True):
        return "XSIZE"
    elif find_value_for_list(in_var, height_c, False):
        return "YSIZE"
    elif find_value_for_list(in_var, height_e, True):
        return "YSIZE"
    elif find_value_for_list(in_var, sizes_e, True):
        return "XSIZE*YSIZE"
    elif find_value_for_list(in_var, sizes_c, False):
        return "XSIZE*YSIZE"
    elif find_value_for_list(in_var, irrelevant_c, False):
        return "2"
    elif find_value_for_list(in_var, irrelevant_e, True):
        return "2"
    return "1"

def edit_values(path:str, device_id):
    a_file = None
    out = []
    try:
        a_file = open(path, "r")
        for line in a_file:
            stripped_line = line.strip()
            out.append(stripped_line)
        a_file.close()
    except UnicodeDecodeError:
        out = []
        a_file = open(path, "r", encoding="latin1")
        for line in a_file:
            stripped_line = line.strip()
            out.append(stripped_line)
        a_file.close()
    
    for c in range(len(out)):
        if out[c].find("=") != -1 and out[c].find("for") == -1 and out[c].find("while") == -1 and out[c].find("auto") == -1 and out[c].find("blocks_") == -1 and out[c].find("matrices_") == -1 and out[c].find("strtol") == -1 and out[c].find("argv") == -1 and out[c].find("cudaError_t") == -1 and out[c].find("cudaGetLastError") == -1 and out[c].find("if") == -1 and out[c].find("cudaSuccess") == -1:
            if out[c].split("=")[0].find("*") == -1:
                left = out[c].split("=")[0]
                out[c] = left + "= " + find_value(left) + ";"
        if out[c] == "cudaSetDevice(0);":
            out[c] = "cudaSetDevice(" + str(device_id) + ");"
    
    fs = open(path, 'w')
    s1 = '\n'.join(out)
    fs.write(s1)
    fs.close()

def main(data_path: str = "./data", device_id: int = 0):
    data_path = Path(data_path)
    csv_in = data_path / "kernel_list_deduplicated.csv"
    if not csv_in.exists():
        print(f"[ERROR] kernel_list.csv not found")
        sys.exit(1)
    df = pd.read_csv(csv_in, low_memory=False)
    # df = df.head(10)  # limite si besoin
    print(f"[INFO] Loaded {len(df)} kernels")
    generated = 0
    failed = 0
    for idx, row in df.iterrows():
        repo = str(row['Repo'])
        under = str(row['underdirectory'])
        func = str(row['function'])
        kernel_dir = data_path / 'kernels' / repo / under
        mainfile = kernel_dir / 'main.cu'
        print(f"[{idx+1}/{len(df)}] Generating main.cu for {func}...", end=" ")
        try:
            remake_main(str(kernel_dir), row['variables'], func)
            edit_values(str(mainfile), device_id)
            generated += 1
            print("OK")
        except Exception as e:
            failed += 1
            print(f"FAILED: {e}")
    print(f"\n[SUMMARY]")
    print(f"  Total:      {len(df)}")
    print(f"  Generated:  {generated}")
    print(f"  Failed:     {failed}")

if __name__ == '__main__':
    data_path = sys.argv[1] if len(sys.argv) > 1 else './data'
    device_id = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    main(data_path, device_id)

