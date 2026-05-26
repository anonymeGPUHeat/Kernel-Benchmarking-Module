import pandas as pd
import sys

def filter_ptx_data(csv_path, output_path=None):
    print(f"[INFO] Reading {csv_path}...")
    df = pd.read_csv(csv_path, low_memory=False)
    initial_rows = len(df)
    print(f"[INFO] Total rows before filtering: {initial_rows}")
    
    if 'ptx_path' not in df.columns:
        print("[ERROR] Column 'ptx_path' not found in CSV!")
        print(f"Available columns: {list(df.columns)}")
        return
    
    df_filtered = df[
        (df['ptx_path'].notna()) & 
        (df['ptx_path'] != '') & 
        (df['ptx_path'] != 'nan')
    ].copy()
    
    rows_after_missing = len(df_filtered)
    removed_missing = initial_rows - rows_after_missing
    df_filtered = df_filtered.drop_duplicates(subset=['ptx_path'], keep='first')
    
    final_rows = len(df_filtered)
    removed_duplicates = rows_after_missing - final_rows
    removed_rows = initial_rows - final_rows
    removal_percentage = (removed_rows / initial_rows * 100) if initial_rows > 0 else 0
    
    print(f"\n{'='*60}")
    print(f"[RESULTS] PTX Feature Filtering Summary")
    print(f"{'='*60}")
    print(f"Initial rows:        {initial_rows}")
    print(f"Removed (no ptx):    {removed_missing}")
    print(f"Removed (duplicates):{removed_duplicates}")
    print(f"Rows removed total:  {removed_rows} ({removal_percentage:.1f}%)")
    print(f"Final rows:          {final_rows}")
    print(f"{'='*60}\n")
    
    if output_path is None:
        if csv_path.endswith('.csv'):
            output_path = csv_path.replace('.csv', '_filtered_full.csv')
        else:
            output_path = csv_path + '_filtered.csv'
    
    df_filtered.to_csv(output_path, index=False)
    print(f"[INFO] Filtered CSV saved to: {output_path}")
    
    print(f"\n[DEBUG] Sample of removed rows (with missing/invalid ptx_path):")
    df_no_ptx = df[
        (df['ptx_path'].isna()) | 
        (df['ptx_path'] == '') | 
        (df['ptx_path'] == 'nan')
    ]
    if len(df_no_ptx) > 0:
        print(df_no_ptx[['function', 'ptx_path']].head(3))
    else:
        print("  None")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python filter_ptx.py <input_csv> [output_csv]")
        print("Example: python filter_ptx.py ../results_temp/runtimes_raw_0.csv")
        sys.exit(1)
    
    input_csv = sys.argv[1]
    output_csv = sys.argv[2] if len(sys.argv) > 2 else None
    
    filter_ptx_data(input_csv, output_csv)
