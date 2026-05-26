import os
import sys
import subprocess
from pathlib import Path
import pandas as pd

#python gen_ptx.py ./data ./results/ptx_2 sm_87

def compile_to_ptx(source_path: str, out_path: str, arch: str = "sm_75") -> bool:
    cmd = f"nvcc -ptx -lcuda -arch={arch} {source_path} -o {out_path}"
    try:
        proc = subprocess.run(
            cmd, shell=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=30
        )
        return proc.returncode == 0
    except Exception:
        return False


def extract_hash_from_ptx_path(ptx_path: str) -> str | None:
    """
    Extracts the hash (filename stem) from a ptx_path like:
      results/ptx/cb078c20c4a5039ff5be752c0ddbbfdcc57b7d304b649cbce2b79cf34acdf9ff.ptx
    Returns None if the path is empty or malformed.
    """
    if not ptx_path or not str(ptx_path).strip():
        return None
    stem = Path(ptx_path).stem
    # Basic sanity check: sha256 hex strings are 64 chars
    if len(stem) == 64 and all(c in "0123456789abcdef" for c in stem.lower()):
        return stem
    return None


def main(data_path: str = "./data", out_dir: str = "./results/ptx", arch: str = "sm_75"):
    """
    Compiles all kernels to PTX, naming each output file using the hash
    already stored in the 'ptx_path' column of the CSV — no re-hashing.

    Skips compilation if the target .ptx file already exists (idempotent).
    """
    data_path = Path(data_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_in = data_path / "ultimate_list_final_GC.csv"
    if not csv_in.exists():
        # Fallback to the deduplicated list if the enriched one isn't there yet
        csv_in = data_path / "kernel_list_deduplicated.csv"
    if not csv_in.exists():
        print(f"[ERROR] No kernel list CSV found in: {data_path}")
        sys.exit(1)

    df = pd.read_csv(csv_in, low_memory=False)
    print(f"[INFO] Loaded {len(df)} rows from {csv_in}")

    if "ptx_path" not in df.columns:
        print("[ERROR] CSV has no 'ptx_path' column — hashes are required by this script.")
        sys.exit(1)

    total      = len(df)
    compiled   = 0
    skipped    = 0   # already compiled (file exists)
    failed     = 0
    no_hash    = 0
    no_source  = 0

    for idx, row in df.iterrows():
        repo  = str(row["Repo"])
        under = str(row["underdirectory"])
        func  = str(row.get("function", "?"))
        label = f"{idx+1}/{total} - {func}"

        # ── 1. Get the pre-computed hash from the CSV ──────────────────────
        file_hash = extract_hash_from_ptx_path(str(row.get("ptx_path", "")))
        if file_hash is None:
            print(f"[SKIP]    {label}: no valid hash in ptx_path, skipping")
            no_hash += 1
            continue

        dest = out_dir / f"{file_hash}.ptx"

        # ── 2. Skip if already compiled ───────────────────────────────────
        if dest.exists():
            print(f"[EXISTS]  {label}: {dest.name}")
            skipped += 1
            continue

        # ── 3. Locate source file ─────────────────────────────────────────
        kernel_dir = data_path / "kernels" / repo / under
        mainfile   = kernel_dir / "main.cu"
        if not mainfile.exists():
            print(f"[MISSING] {label}: main.cu not found at {mainfile}")
            no_source += 1
            failed += 1
            continue

        # ── 4. Compile directly to the hash-named destination ─────────────
        print(f"[COMPILE] {label} → {dest.name} ...", end=" ", flush=True)
        success = compile_to_ptx(str(mainfile), str(dest), arch=arch)

        if success and dest.exists():
            print("OK")
            compiled += 1
        else:
            print("FAILED")
            failed += 1
            if dest.exists():          # partial output — clean up
                dest.unlink()

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n[SUMMARY]")
    print(f"  Total rows:        {total}")
    print(f"  Compiled:          {compiled}")
    print(f"  Already existed:   {skipped}")
    print(f"  Failed:            {failed}  (no source: {no_source})")
    print(f"  Skipped (no hash): {no_hash}")
    print(f"  Output directory:  {out_dir}")


if __name__ == "__main__":
    # Usage: python generate_ptx_from_csv.py [data_path] [out_dir] [arch]
    # Example: python generate_ptx_from_csv.py ./data ./results/ptx sm_75
    data_path = sys.argv[1] if len(sys.argv) > 1 else "./data"
    out_dir   = sys.argv[2] if len(sys.argv) > 2 else "./results/ptx"
    arch      = sys.argv[3] if len(sys.argv) > 3 else "sm_75"
    main(data_path, out_dir, arch)
