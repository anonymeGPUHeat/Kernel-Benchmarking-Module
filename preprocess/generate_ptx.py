import os
import sys
import subprocess
import hashlib
from pathlib import Path
import pandas as pd


def compile_to_ptx(source_path: str, out_path: str, arch: str = "sm_75") -> bool:
    cmd = f"nvcc -ptx -arch={arch} {source_path} -o {out_path}"
    try:
        proc = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
        return proc.returncode == 0
    except Exception:
        return False


def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    h.update(filepath.read_bytes())
    return h.hexdigest()


def main(data_path: str = "./data", out_dir: str = "./results/ptx", arch: str = "sm_75"):
    """
    compiles all kernels to ptx and adds ptx_path column to the csv of kernels list
    deduplicates identical ptx files using sha256 hash by comparing them
    """
    data_path = Path(data_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # read kernel list
    csv_in = data_path / "kernel_list_deduplicated.csv"
    if not csv_in.exists():
        print(f"[ERROR] kernels list csv not found not found: {csv_in}")
        sys.exit(1)
    
    df = pd.read_csv(csv_in, low_memory=False)
    #df = df.head(15)
    print(f"[INFO] Loaded {len(df)} kernels from {csv_in}")
    # add ptx_path column if doesn't exist
    if 'ptx_path' not in df.columns:
        df['ptx_path'] = ""
    # track unique ptx files by hash (deduplication)
    hash_to_path = {}
    total = len(df)
    compiled = 0
    failed = 0
    deduplicated = 0
    for idx, row in df.iterrows():
        repo = str(row['Repo'])
        under = str(row['underdirectory'])
        func = str(row['function'])
        # find main.cu for this kernel
        kernel_dir = data_path / 'kernels' / repo / under
        mainfile = kernel_dir / 'main.cu'
        if not mainfile.exists():
            print(f"[SKIP] {idx+1}/{total} - {func}: main.cu not found")
            df.at[idx, 'ptx_path'] = ""
            failed += 1
            continue
        # compile to temporary ptx file
        tmp_ptx = out_dir / f"tmp_{repo}_{under}.ptx"
        print(f"[COMPILE] {idx+1}/{total} - {func}...", end=" ")
        success = compile_to_ptx(str(mainfile), str(tmp_ptx), arch=arch)
        if not success or not tmp_ptx.exists():
            print("FAILED")
            df.at[idx, 'ptx_path'] = ""
            failed += 1
            if tmp_ptx.exists():
                tmp_ptx.unlink()
            continue
        # calculate hash to deduplicate identical ptx files
        h = sha256_file(tmp_ptx)
        # check if this exact ptx already exists
        if h in hash_to_path:
            # reuse existing ptx file
            dest = hash_to_path[h]
            deduplicated += 1
            print(f"DEDUP (hash: {h[:16]}...)")
        else:
            # save new unique ptx file
            dest = out_dir / f"{h}.ptx"
            dest.write_bytes(tmp_ptx.read_bytes())
            hash_to_path[h] = dest
            compiled += 1
            print(f"OK (hash: {h[:16]}...)")
        # cleanup temp file
        if tmp_ptx.exists():
            try:
                tmp_ptx.unlink()
            except Exception:
                pass    
        # store relative path in csv 
        rel_path = os.path.relpath(dest, start='.')
        rel_path = rel_path.replace('\\', '/')
        df.at[idx, 'ptx_path'] = rel_path
    # save updated csv with ptx_path column
    out_csv = data_path / 'kernel_list_with_ptx.csv'
    df.to_csv(out_csv, index=False)
    print(f"\n[SUMMARY]")
    print(f"  Total kernels:     {total}")
    print(f"  Compiled:          {compiled}")
    print(f"  Deduplicated:      {deduplicated}")
    print(f"  Failed:            {failed}")
    print(f"  Unique PTX files:  {len(hash_to_path)}")
    print(f"  Output CSV:        {out_csv}")


if __name__ == '__main__':
    # usage: python generate_ptx.py [data_path] [output_dir] [arch]
    # example python generate_ptx.py ./data ./results/ptx sm_75
    data_path = sys.argv[1] if len(sys.argv) > 1 else './data'
    out_dir = sys.argv[2] if len(sys.argv) > 2 else './results/ptx'
    arch = sys.argv[3] if len(sys.argv) > 3 else 'sm_75'
    #max_kernels = int(sys.argv[4]) if len(sys.argv) > 4 else None
    main(data_path, out_dir, arch)
