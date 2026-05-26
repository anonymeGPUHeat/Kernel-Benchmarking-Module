import sys
import argparse
import pandas as pd

KEY_COLS = ['path','function', 'ptx_path', 'blocks', 'matrix', 'run_id']

def merge_files(input_files, output_file):
    dfs = []
    for f in input_files:
        try:
            df = pd.read_csv(f, low_memory=False)
            print(f"  Loaded {f}: {len(df)} rows")
            dfs.append(df)
        except Exception as e:
            print(f"  [WARNING] Could not read {f}: {e}")

    if not dfs:
        print("[ERROR] No files loaded.")
        sys.exit(1)

    combined = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal before dedup: {len(combined)} rows")

    key_cols = [c for c in KEY_COLS if c in combined.columns]
    print(f"Deduplicating on: {key_cols}")

    merged = combined.drop_duplicates(subset=key_cols, keep='last')
    print(f"Total after dedup:  {len(merged)} rows")

    merged.to_csv(output_file, index=False)
    print(f"\nSaved to: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge runtimes CSV files without duplicates.")
    parser.add_argument("inputs", nargs="+", help="Input CSV files to merge")
    parser.add_argument("-o", "--output", default="merged_runtimes.csv", help="Output CSV file (default: merged_runtimes.csv)")
    args = parser.parse_args()

    print(f"Merging {len(args.inputs)} file(s)...")
    merge_files(args.inputs, args.output)
