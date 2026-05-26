import re
import sys
import subprocess
import argparse
import pandas as pd
from pathlib import Path

ARCH = "sm_87"
PTXAS_COLUMNS = ["registers","barriers","smem_bytes","stack_frame_bytes", "spill_store_bytes", "spill_load_bytes"]
KEY_COLS_IN = ["path", "function", "blocks", "matrix", "ptx_path"]
KEY_COLS_OUT = ["path", "function", "ptx_path"]
FAILED_ROW = {col: -1 for col in PTXAS_COLUMNS}



def compile_cu(cu_path: Path, arch: str) -> tuple[bool, str]:
    cmd = [ "nvcc", f"-arch={arch}", "-Xptxas", "-v", "-o", "/dev/null", str(cu_path),"-lcuda"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    success = result.returncode == 0
    if not success:
        print(f"  [WARN] nvcc returned code {result.returncode} for {cu_path.name}")
        print(f"         {result.stderr[:300]}")
    return success, result.stderr




def demangle(mangled: str) -> str:
    try:
        r = subprocess.run( ["c++filt", mangled],  capture_output=True, text=True, timeout=5)
        return r.stdout.strip()
    except Exception:
        return mangled


def match_mangled_to_function(mangled_name: str, function_name: str) -> bool:
    demangled = demangle(mangled_name)
    if function_name in demangled:
        return True
    if function_name in mangled_name:
        return True
    return False


def parse_ptxas_stderr(stderr: str) -> dict[str, dict]:
    parts = re.split( r"ptxas info\s+: Compiling entry function '([^']+)'", stderr )
    parts = re.split(r"ptxas info\s+: Compiling entry function '([^']+)'", stderr)
    kernels: dict[str, dict] = {}
    for i in range(1, len(parts), 2):
        mangled = parts[i]
        body    = parts[i + 1] if i + 1 < len(parts) else ""
        kernels[mangled] = _parse_kernel_block(body)
    return kernels


def _parse_kernel_block(body: str) -> dict:
    info = { "registers": 0,"barriers": 0,"smem_bytes": 0, "stack_frame_bytes": 0, "spill_store_bytes": 0,  "spill_load_bytes":  0}
    m = re.search(r"Used\s+(\d+)\s+registers", body)
    if m: info["registers"] = int(m.group(1))
    m = re.search(r"used\s+(\d+)\s+barriers", body)
    if m: info["barriers"] = int(m.group(1))
    m = re.search(r"(\d+)\s+bytes\s+smem", body)
    if m: info["smem_bytes"] = int(m.group(1))
    m = re.search(r"(\d+)\s+bytes\s+stack\s+frame", body)
    if m: info["stack_frame_bytes"] = int(m.group(1))
    m = re.search(r"(\d+)\s+bytes\s+spill\s+stores", body)
    if m: info["spill_store_bytes"] = int(m.group(1))
    m = re.search(r"(\d+)\s+bytes\s+spill\s+loads", body)
    if m: info["spill_load_bytes"] = int(m.group(1))
    return info


def process_cu_file(cu_path: Path, arch: str) -> dict[str, dict]:
    _, stderr = compile_cu(cu_path, arch)
    if "Compiling entry function" not in stderr:
        return {} 
    return parse_ptxas_stderr(stderr)


def resolve_ptxas_for_function( ptxas_map: dict[str, dict], function_name: str) -> dict:
    for mangled, info in ptxas_map.items():
        if match_mangled_to_function(mangled, function_name):
            return info
    print(f"  [WARN] No ptxas match for '{function_name}' "
          f"in {list(ptxas_map.keys())}")
    return FAILED_ROW.copy()


def resolve_cu_path(row: pd.Series) -> Path | None:
    p = Path(str(row["path"]))
    if p.suffix == ".cu" and p.exists():
        return p
    if p.is_dir():
        candidate = p / f"{row['function']}.cu"
        if candidate.exists():
            return candidate
        matches = list(p.glob("*.cu"))
        if len(matches) == 1:
            return matches[0]
    return None



def main():
    parser = argparse.ArgumentParser(description="Extract ptxas info into CSV")
    parser.add_argument("--input",  required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--arch", default=ARCH,   help="GPU arch (default: sm_87)")
    args = parser.parse_args()
    df = pd.read_csv(args.input, low_memory=False)
    print(f"[INFO] Loaded {len(df)} rows from {args.input}")
    missing = [c for c in KEY_COLS_IN if c not in df.columns]
    if missing:
        print(f"[ERROR] Missing required columns: {missing}")
        sys.exit(1)
    unique_kernels = (df[KEY_COLS_IN] .drop_duplicates(subset=["path", "function", "ptx_path"]).reset_index(drop=True))
    print(f"[INFO] {len(unique_kernels)} unique kernels "
          f"(from {len(df)} total rows : {len(df) - len(unique_kernels)} duplicates dropped)")

    for col in PTXAS_COLUMNS:
        unique_kernels[col] = -1

    cu_cache:  dict[str, dict] = {}  
    ok_count   = 0
    fail_count = 0
    match_fail = 0

    for idx, row in unique_kernels.iterrows():
        func    = str(row["function"])
        cu_path = resolve_cu_path(row)

        if cu_path is None:
            print(f"[{idx}] SKIP '{func}' — .cu not found (path={row['path']})")
            fail_count += 1
            continue

        cu_key = str(cu_path.resolve())

        if cu_key not in cu_cache:
            print(f"[{idx}] Compiling {cu_path.name} ...", end=" ", flush=True)
            cu_cache[cu_key] = process_cu_file(cu_path, args.arch)
            print(f"→ found {len(cu_cache[cu_key])} kernel(s)")

        ptxas_map = cu_cache[cu_key]

        if not ptxas_map:
            fail_count += 1
            continue

        info = resolve_ptxas_for_function(ptxas_map, func)

        if info == FAILED_ROW:
            match_fail += 1
        else:
            ok_count += 1

        for col in PTXAS_COLUMNS:
            unique_kernels.at[idx, col] = info[col]

    out_cols = KEY_COLS_OUT + PTXAS_COLUMNS
    out_df   = unique_kernels[out_cols]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print(f"\n[SUMMARY]")
    print(f"  Unique kernels      : {len(unique_kernels)}")
    print(f"  Successfully parsed : {ok_count}")
    print(f"  Compile failures    : {fail_count}")
    print(f"  Match failures      : {match_fail}")
    print(f"  Output written to   : {out_path}")

    extracted = out_df[out_df["registers"] != -1]
    if not extracted.empty:
        print(f"\n[SAMPLE] First 5 rows:")
        print(extracted[["function"] + PTXAS_COLUMNS].head().to_string(index=False))


if __name__ == "__main__":
    main()
