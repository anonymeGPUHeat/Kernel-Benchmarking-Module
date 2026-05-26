"""
working_set.py
==============
Compute the accurate working set size for each profiled kernel configuration,
using the EXACT same variable-to-size mapping that mainfilev3.py / remakemain.py
used when generating the main.cu that was compiled and profiled.

Key design principle
--------------------
The working set we compute here must reflect what was ACTUALLY allocated in the
binary — not a theoretical analysis of what the kernel "should" need.
Since the pipeline uses find_value() to map each argument to one of:
    XSIZE*YSIZE, XSIZE, YSIZE, 2, 1
the working set is computed from those same mappings, not from a separate heuristic.

Usage (standalone)
------------------
    python working_set.py \
        --csv   data/kernel_list_with_ptx.csv \
        --out   results_temp/working_sets.csv \
        --sizes "240,240;496,496;784,784;1016,1016;1232,1232;1680,1680;2024,2024"

Usage (as a module)
-------------------
    from working_set import compute_working_set_for_config, MATRIX_SIZES
    ws = compute_working_set_for_config(variables_str, xsize, ysize)
"""

import ast
import argparse
import pandas as pd
import sys
from itertools import product

# ---------------------------------------------------------------------------
# Type size table — exhaustive for CUDA kernels
# ---------------------------------------------------------------------------
TYPE_SIZES = {
    # Scalars
    'char':              1,
    'unsigned char':     1,
    'uchar':             1,
    'signed char':       1,
    'short':             2,
    'unsigned short':    2,
    'ushort':            2,
    'int':               4,
    'unsigned int':      4,
    'uint':              4,
    'long':              8,   # 64-bit on Linux/aarch64 (your Orin target)
    'unsigned long':     8,
    'ulong':             8,
    'long long':         8,
    'unsigned long long':8,
    'float':             4,
    'double':            8,
    'bool':              1,
    # CUDA vector types — 2-component
    'char2':             2,
    'uchar2':            2,
    'short2':            4,
    'ushort2':           4,
    'int2':              8,
    'uint2':             8,
    'long2':             16,
    'ulong2':            16,
    'float2':            8,
    'double2':           16,
    # CUDA vector types — 4-component
    'char4':             4,
    'uchar4':            4,
    'short4':            8,
    'ushort4':           8,
    'int4':              16,
    'uint4':             16,
    'long4':             32,
    'ulong4':            32,
    'float4':            16,
    'double4':           32,
    # Half precision
    'half':              2,
    'half2':             4,
    '__half':            2,
    '__half2':           4,
    # Complex types
    'cuComplex':         8,
    'cuFloatComplex':    8,
    'cuDoubleComplex':   16,
    'thrust::complex<float>':  8,
    'thrust::complex<double>': 16,
}

# What find_value() returns for each category — mirroring remakemain.py exactly
# We re-implement find_value() here so working_set.py is self-contained
# and stays in sync with any future changes.

def _find_value_for_list(var_lower: str, checklist, exact: bool) -> bool:
    if exact:
        return var_lower in checklist
    return any(var_lower.find(l) != -1 for l in checklist)


def find_value_expr(var_name: str, type_decl: str = '') -> str:
    """
    Returns the symbolic size expression that remakemain.find_value() would
    assign to this argument.

    The original find_value() receives the full declaration line like
    "float *result = ..." and does in_var.split()[1] to get the variable name.
    We accept var_name and type_decl separately for clarity.

    Possible return values: 'XSIZE*YSIZE', 'XSIZE', 'YSIZE', '2', '1'

    IMPORTANT: for pointer arguments (*), if no heuristic matches the name,
    the default is 'XSIZE*YSIZE' (not '1') — because the original code only
    returns '1' as a last resort for scalar-like names. Pointer args that
    don't match anything semantically meaningful (like 'result', 'output',
    'data', 'buf') should be treated as full-matrix buffers.
    """
    v = var_name
    is_pointer = '*' in type_decl

    # Explicit X/Y dimension indicators
    if (v.endswith('X') or 'SizeX' in v or 'sizeX' in v or
            v.endswith('_x') or v.endswith('_X')):
        return 'XSIZE'
    if (v.endswith('Y') or 'SizeY' in v or 'sizeY' in v or
            v.endswith('_y') or v.endswith('_Y')):
        return 'YSIZE'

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

    if _find_value_for_list(v, width_c,      False): return 'XSIZE'
    if _find_value_for_list(v, width_e,      True):  return 'XSIZE'
    if _find_value_for_list(v, height_c,     False): return 'YSIZE'
    if _find_value_for_list(v, height_e,     True):  return 'YSIZE'
    if _find_value_for_list(v, sizes_e,      True):  return 'XSIZE*YSIZE'
    if _find_value_for_list(v, sizes_c,      False): return 'XSIZE*YSIZE'
    if _find_value_for_list(v, irrelevant_c, False): return '2'
    if _find_value_for_list(v, irrelevant_e, True):  return '2'

    # Final fallback — differs between pointer and scalar args:
    # Pointer with unrecognised name → treat as full-matrix buffer (XSIZE*YSIZE)
    # Scalar with unrecognised name  → '1' (original behaviour)
    return 'XSIZE*YSIZE' if is_pointer else '1'


def eval_size_expr(expr: str, xsize: int, ysize: int) -> int:
    """Evaluate a symbolic size expression to an integer."""
    return eval(expr, {"XSIZE": xsize, "YSIZE": ysize})


# ---------------------------------------------------------------------------
# Type resolution
# ---------------------------------------------------------------------------

def resolve_type_size(raw_type: str) -> tuple[int, bool]:
    """
    Returns (size_in_bytes, is_known).
    Strips pointer star, const, volatile, __restrict__ before lookup.
    Falls back to 4 bytes if unknown, but flags it.
    """
    clean = (raw_type
             .replace('const ', '').replace('const\t', '')
             .replace('volatile ', '')
             .replace('__restrict__', '').replace('__restrict', '')
             .replace('*', '')
             .strip())

    # Direct lookup
    if clean in TYPE_SIZES:
        return TYPE_SIZES[clean], True

    # Try lowercase
    if clean.lower() in TYPE_SIZES:
        return TYPE_SIZES[clean.lower()], True

    # struct / typedef / user-defined — unknown, flag it
    return 4, False


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_working_set_for_config(
        variables: list,
        xsize: int,
        ysize: int,
        l2_size_bytes: int = 2 * 1024 * 1024   # 2 MB on your Orin
) -> dict:
    """
    Compute the accurate working set for one (kernel, matrix_size) configuration.

    Parameters
    ----------
    variables : list of (type_decl_str, var_name_str)
        Parsed from the CSV 'variables' column via ast.literal_eval().
        Example: [('float *', 'A'), ('double *', 'B'), ('int', 'n')]
    xsize, ysize : int
        Matrix dimensions for this configuration.
    l2_size_bytes : int
        Device L2 size, used to compute pressure ratios.

    Returns
    -------
    dict with:
        total_bytes         — total bytes allocated across all pointer args
        total_MB            — same in MB
        num_pointers        — number of pointer arguments
        num_scalars         — number of scalar arguments
        pointer_details     — per-pointer breakdown list
        scalar_details      — per-scalar list
        has_unknown_types   — True if any type had to fall back to 4B default
        unknown_types       — list of type names that were unknown
        ws_to_L2_ratio      — working_set / L2_size (>1 means pressure guaranteed)
        ws_overflow_MB      — max(0, working_set - L2_size) in MB
        bytes_per_element   — total_bytes / (xsize * ysize)
    """
    total_bytes    = 0
    ptr_details    = []
    scalar_details = []
    unknown_types  = []

    for type_decl, var_name in variables:
        clean = (type_decl
                 .replace('const ', '').replace('const\t', '')
                 .replace('volatile ', '')
                 .replace('__restrict__', '').replace('__restrict', '')
                 .strip())

        if '*' in clean:
            # --- Pointer argument ---
            type_name           = clean.replace('*', '').strip()
            elem_size, is_known = resolve_type_size(type_name)

            if not is_known:
                unknown_types.append(type_name)

            # Determine the element count using the SAME logic as find_value()
            # We pass the var_name (not the type) to find_value_expr, because
            # find_value() splits on space and takes [1] — the variable name.
            size_expr  = find_value_expr(var_name, type_decl=clean)
            num_elems  = eval_size_expr(size_expr, xsize, ysize)
            alloc_B    = num_elems * elem_size

            total_bytes += alloc_B
            ptr_details.append({
                'name':       var_name,
                'type':       type_name,
                'elem_size':  elem_size,
                'size_expr':  size_expr,           # e.g. 'XSIZE*YSIZE'
                'num_elems':  num_elems,
                'alloc_B':    alloc_B,
                'alloc_MB':   alloc_B / 1_048_576,
                'known_type': is_known,
            })
        else:
            # --- Scalar argument — does NOT contribute to working set ---
            scalar_details.append({
                'name': var_name,
                'type': clean,
            })

    has_unknown = len(unknown_types) > 0
    n_elems     = xsize * ysize if (xsize * ysize) > 0 else 1

    return {
        'xsize':              xsize,
        'ysize':              ysize,
        'total_bytes':        total_bytes,
        'total_MB':           total_bytes / 1_048_576,
        'num_pointers':       len(ptr_details),
        'num_scalars':        len(scalar_details),
        'pointer_details':    ptr_details,
        'scalar_details':     scalar_details,
        'has_unknown_types':  has_unknown,
        'unknown_types':      unknown_types,
        # L2 pressure metrics (Orin: 2 MB L2)
        'ws_to_L2_ratio':     total_bytes / l2_size_bytes,
        'ws_overflow_MB':     max(0, total_bytes - l2_size_bytes) / 1_048_576,
        # Intensity proxy
        'bytes_per_element':  total_bytes / n_elems,
    }


def compute_working_set_all_matrices(
        variables: list,
        matrix_sizes: list,
        l2_size_bytes: int = 2 * 1024 * 1024
) -> list:
    """
    Compute working set for every matrix size in the config.

    Returns a flat list of dicts, one per matrix size,
    each containing all fields from compute_working_set_for_config
    plus xsize and ysize.
    """
    results = []
    for xsize, ysize in matrix_sizes:
        ws = compute_working_set_for_config(
            variables, xsize, ysize, l2_size_bytes
        )
        results.append(ws)
    return results


# ---------------------------------------------------------------------------
# Batch processing — generate working_sets.csv from kernel_list CSV
# ---------------------------------------------------------------------------

DEFAULT_MATRIX_SIZES = [
    (240, 240), (496, 496), (784, 784), (1016, 1016),
    (1232, 1232), (1680, 1680), (2024, 2024)
]
L2_SIZE_BYTES = 2 * 1024 * 1024   # Orin: 2 MB


def process_kernel_list(csv_path: str, matrix_sizes: list) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"[INFO] Loaded {len(df)} kernels from {csv_path}")

    rows = []
    unknown_type_registry = {}   # type_name -> count of kernels affected
    n_failed = 0

    for idx, row in df.iterrows():
        func = str(row['function'])
        try:
            variables = ast.literal_eval(str(row['variables']))
        except Exception as e:
            print(f"  [WARN] {func}: could not parse variables — {e}")
            n_failed += 1
            continue

        for xsize, ysize in matrix_sizes:
            ws = compute_working_set_for_config(variables, xsize, ysize, L2_SIZE_BYTES)

            flat = {
                'Repo':            row.get('Repo', ''),
                'underdirectory':  row.get('underdirectory', ''),
                'function':        func,
                'xsize':           xsize,
                'ysize':           ysize,
                'num_pointers':    ws['num_pointers'],
                'num_scalars':     ws['num_scalars'],
                'total_bytes':     ws['total_bytes'],
                'total_MB':        round(ws['total_MB'], 4),
                'ws_to_L2_ratio':  round(ws['ws_to_L2_ratio'], 4),
                'ws_overflow_MB':  round(ws['ws_overflow_MB'], 4),
                'bytes_per_element': round(ws['bytes_per_element'], 4),
                'has_unknown_types': ws['has_unknown_types'],
                'unknown_types':   ','.join(ws['unknown_types']) if ws['unknown_types'] else '',
                # Pointer breakdown as a compact string for inspection
                'pointer_breakdown': ' | '.join(
                    f"{p['name']}:{p['type']}[{p['size_expr']}]={p['alloc_MB']:.3f}MB"
                    for p in ws['pointer_details']
                ),
            }
            rows.append(flat)

            for t in ws['unknown_types']:
                unknown_type_registry[t] = unknown_type_registry.get(t, 0) + 1

    result_df = pd.DataFrame(rows)

    print(f"[INFO] Computed working sets for {len(df) - n_failed} kernels "
          f"× {len(matrix_sizes)} matrix sizes = {len(result_df)} rows")
    if n_failed:
        print(f"  [WARN] {n_failed} kernels skipped (unparseable variables)")
    if unknown_type_registry:
        print(f"  [WARN] Unknown types (defaulted to 4B) — top occurrences:")
        for t, count in sorted(unknown_type_registry.items(), key=lambda x: -x[1])[:10]:
            print(f"    '{t}' in {count} kernel×matrix rows")

    return result_df


def print_summary(df: pd.DataFrame):
    """Print a human-readable summary of the working set distribution."""
    per_kernel = df.groupby('function').agg(
        total_MB_min=('total_MB', 'min'),
        total_MB_max=('total_MB', 'max'),
        ws_to_L2_min=('ws_to_L2_ratio', 'min'),
        ws_to_L2_max=('ws_to_L2_ratio', 'max'),
    ).reset_index()

    print(f"\n{'='*70}")
    print(f"  WORKING SET SUMMARY  (across {df['function'].nunique()} kernels)")
    print(f"{'='*70}")
    print(f"  Matrix range: {df['xsize'].min()}×{df['ysize'].min()} "
          f"→ {df['xsize'].max()}×{df['ysize'].max()}")
    print(f"\n  L2 pressure distribution (ws / L2_size, per matrix size):")

    for label, lo, hi in [
        ("Fits in L2 (ratio < 1)",        0,   1),
        ("2× L2 (ratio 1–2)",             1,   2),
        ("Large pressure (ratio 2–10)",    2,  10),
        ("Extreme pressure (ratio > 10)", 10, 1e9),
    ]:
        count = ((df['ws_to_L2_ratio'] >= lo) & (df['ws_to_L2_ratio'] < hi)).sum()
        pct   = 100 * count / len(df)
        print(f"    {label:<40} {count:>6} configs  ({pct:.1f}%)")

    print(f"\n  Working set range across all configs:")
    print(f"    Min:  {df['total_MB'].min():.3f} MB")
    print(f"    P25:  {df['total_MB'].quantile(0.25):.3f} MB")
    print(f"    P50:  {df['total_MB'].quantile(0.50):.3f} MB")
    print(f"    P75:  {df['total_MB'].quantile(0.75):.3f} MB")
    print(f"    Max:  {df['total_MB'].max():.3f} MB")

    unknown_pct = 100 * df['has_unknown_types'].mean()
    print(f"\n  Kernels with unknown types (4B fallback): {unknown_pct:.1f}%")
    print(f"{'='*70}\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_sizes(s: str) -> list:
    """Parse '240,240;496,496;...' into [(240,240), (496,496), ...]"""
    result = []
    for pair in s.split(';'):
        parts = pair.strip().split(',')
        result.append((int(parts[0]), int(parts[1])))
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Compute accurate working set sizes for all kernels in the pipeline"
    )
    parser.add_argument('--csv',  required=True,
                        help='kernel_list CSV (with variables column)')
    parser.add_argument('--out',  required=True,
                        help='Output CSV path')
    parser.add_argument('--sizes', default=None,
                        help='Matrix sizes as "W,H;W,H;..." '
                             '(default: the 7 sizes from config.py)')
    args = parser.parse_args()

    matrix_sizes = parse_sizes(args.sizes) if args.sizes else DEFAULT_MATRIX_SIZES

    result_df = process_kernel_list(args.csv, matrix_sizes)
    print_summary(result_df)
    result_df.to_csv(args.out, index=False)
    print(f"[SAVED] Working set table → {args.out}")


if __name__ == '__main__':
    main()
