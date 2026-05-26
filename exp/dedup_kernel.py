#!/usr/bin/env python3
import pandas as pd
import hashlib
from pathlib import Path
def get_code_hash(repo, subdir):
    """Get MD5 hash of kernel code"""
    kernel_dir = Path(f"data/kernels/{repo}/{subdir}")
    cu_files = list(kernel_dir.glob('*.cu'))
    kernel_cu = [f for f in cu_files if f.name != 'main.cu']
    if kernel_cu:
        try:
            with open(kernel_cu[0], 'rb') as f:
                code = f.read()
                return hashlib.md5(code).hexdigest()
        except:
            pass
    return None

def main():
    #keep only kernels with distinct code hashes
    df = pd.read_csv('data/kernel_list.csv')
    print(f"\nOriginal dataset: {len(df)} kernel instances")
    kept_rows = []
    stats = {}
    grouped = df.groupby('function')
    print(f"\nProcessing {len(grouped)} unique kernel names...")
    print()
    for kernel_name, group in grouped:
        #calculate hash for each instance
        hashes_seen = {}  # hash -> first row with that hash
        for idx, row in group.iterrows():
            code_hash = get_code_hash(row['Repo'], row['underdirectory'])
            if code_hash:
                if code_hash not in hashes_seen:
                    hashes_seen[code_hash] = row
                    kept_rows.append(row)
        total_instances = len(group)
        unique_kept = len(hashes_seen)
        removed = total_instances - unique_kept
        stats[kernel_name] = { 'total': total_instances,
            'kept': unique_kept, 'removed': removed }
        if total_instances > 1:
            if unique_kept == 1:
                status = "IDENTICAL"
            elif unique_kept == total_instances:
                status = "ALL_UNIQUE"
            else:
                status = "DIFFERENT"
            print(f"{kernel_name:<40} {total_instances:>4} → {unique_kept:>4}  ({status})")

    kept_df = pd.DataFrame(kept_rows)
    output_file = 'data/kernel_list_deduplicated.csv'
    kept_df.to_csv(output_file, index=False)
    print("\nSUMMARY : ")
    total_removed = sum(s['removed'] for s in stats.values())
    print(f"\nBEFORE: {len(df)} kernel instances")
    print(f"AFTER:  {len(kept_df)} unique implementations")
    print(f"REMOVED: {total_removed} duplicates ({100*total_removed/len(df):.1f}%)")

if __name__ == "__main__":
    main()