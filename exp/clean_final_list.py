import pandas as pd

ULTIMATE_FILE = "data/ultimate_list.csv"
STATS_FILE = "results_temp/runtimes_stats_contention_0.csv"
OUTPUT_FILE = "data/ultimate_list_final_GC.csv"

# -----------------------------
# Load files
# -----------------------------
ultimate = pd.read_csv(ULTIMATE_FILE)
stats = pd.read_csv(STATS_FILE)

# -----------------------------
# Extract (Repo, underdirectory) from stats paths
# Example:
# ./data/kernels/1/10/main.cu
# -> Repo=1, underdirectory=10
# -----------------------------
def extract_repo_under(path):
    if pd.isna(path):
        return None, None

    parts = str(path).strip().split("/")

    # Expected structure: ./data/kernels/Repo/underdirectory/main.cu
    if len(parts) < 5:
        return None, None

    try:
        repo = parts[3]
        under = parts[4]
        return str(repo), str(under)
    except Exception:
        return None, None


# Build set of valid (Repo, underdirectory)
repo_under_set = set()

for path in stats["path"].dropna().unique():
    repo, under = extract_repo_under(path)
    if repo is not None and under is not None:
        repo_under_set.add((repo, under))

print(f"[INFO] Unique kernels in stats: {len(repo_under_set)}")


# -----------------------------
# Normalize ultimate_list columns
# -----------------------------
ultimate["Repo"] = ultimate["Repo"].astype(str)
ultimate["underdirectory"] = ultimate["underdirectory"].astype(str)

# -----------------------------
# Filter ultimate_list
# -----------------------------
filtered = ultimate[
    ultimate.apply(
        lambda row: (row["Repo"], row["underdirectory"]) in repo_under_set,
        axis=1
    )
]

# -----------------------------
# Find missing rows (DEBUG)
# -----------------------------
missing = ultimate[
    ~ultimate.apply(
        lambda row: (row["Repo"], row["underdirectory"]) in repo_under_set,
        axis=1
    )
]

print(f"[INFO] Missing kernels: {len(missing)}")

# Print a few examples
print("\n[EXAMPLES of missing kernels]")
print(missing[["Repo", "underdirectory", "function"]].head(15).to_string(index=False))

# -----------------------------
# Save output
# -----------------------------
filtered.to_csv(OUTPUT_FILE, index=False)

print(f"[DONE] Original rows: {len(ultimate)}")
print(f"[DONE] Filtered rows: {len(filtered)}")
print(f"[DONE] Output saved to: {OUTPUT_FILE}")
