#!/usr/bin/env python3
import pandas as pd
import sys
from pathlib import Path

def clean_csv_by_name(csv_path: str, output_path: str = None):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"Error: {csv_path} not found!")
        sys.exit(1)
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"Loaded {len(df)} rows")
    print()
    #show stats before
    print("BEFORE CLEANING\n")
    print(f"Total rows: {len(df)}")
    print(f"Unique function names:{df['function'].nunique()}")
    print(f"Unique repos: {df['Repo'].nunique()}")
    #remove duplicates by function name (keep first)
    df_cleaned = df.drop_duplicates(subset=['function'], keep='first')
    # show stats after
    print("\nAFTER CLEANING\n")
    print(f"Total rows: {len(df_cleaned)}")
    print(f"Unique function names:{df_cleaned['function'].nunique()}")
    print(f"Unique repos: {df_cleaned['Repo'].nunique()}")
    print(f"Removed: {len(df) - len(df_cleaned)} rows")
    print(f"Kept: {len(df_cleaned)} rows ({100 * len(df_cleaned) / len(df):.1f}%)")
    #save
    if output_path is None:
        output_path = csv_path.parent / f"{csv_path.stem}_cleaned.csv"
    else:
        output_path = Path(output_path)
    df_cleaned.to_csv(output_path, index=False)
    print(f"saved to: {output_path}")
    return df_cleaned

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Remove duplicate kernel names from CSV')
    parser.add_argument('input', help='Input CSV file (e.g., kernel_list.csv)')
    parser.add_argument('--output', '-o', help='Output CSV file (default: <input>_cleaned.csv)')
    args = parser.parse_args()
    clean_csv_by_name(args.input, args.output)
