import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ===============================
# CONFIG
# ===============================
INPUT_FILE = "STATS_ISOLATION.csv"
OUTPUT_DIR = "full_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===============================
# LOAD
# ===============================
df = pd.read_csv(INPUT_FILE)

# Keep only numeric columns
num_cols = df.select_dtypes(include=[np.number]).columns

print(f"Total numeric metrics: {len(num_cols)}")

# ===============================
# STATS SUMMARY
# ===============================
summary = pd.DataFrame()

summary["mean"] = df[num_cols].mean()
summary["std"] = df[num_cols].std()
summary["min"] = df[num_cols].min()
summary["p1"] = df[num_cols].quantile(0.01)
summary["p5"] = df[num_cols].quantile(0.05)
summary["p50"] = df[num_cols].quantile(0.5)
summary["p95"] = df[num_cols].quantile(0.95)
summary["p99"] = df[num_cols].quantile(0.99)
summary["max"] = df[num_cols].max()
summary["skew"] = df[num_cols].skew()

summary.to_csv(f"{OUTPUT_DIR}/summary_stats.csv")

print("✅ Summary stats saved")

# ===============================
# OUTLIERS (IQR)
# ===============================
outlier_info = []

for col in num_cols:
    series = df[col].dropna()

    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = ((series < lower) | (series > upper)).sum()

    outlier_info.append({
        "metric": col,
        "outlier_count": outliers,
        "outlier_ratio": outliers / len(series)
    })

pd.DataFrame(outlier_info).to_csv(f"{OUTPUT_DIR}/outliers.csv", index=False)

print("✅ Outlier stats saved")

# ===============================
# PLOTTING FUNCTION
# ===============================
def plot_metric(col):
    series = df[col].dropna()

    # -------- Histogram
    plt.figure()
    plt.hist(series, bins=50)
    plt.title(col)
    plt.savefig(f"{OUTPUT_DIR}/hist_{col}.png")
    plt.close()

    # -------- Log Histogram (IMPORTANT)
    if (series > 0).any():
        plt.figure()
        plt.hist(series[series > 0], bins=50)
        plt.yscale("log")
        plt.title(col + " (log scale)")
        plt.savefig(f"{OUTPUT_DIR}/hist_log_{col}.png")
        plt.close()

    # -------- Boxplot (BEST for outliers)
    plt.figure()
    plt.boxplot(series)
    plt.title(col)
    plt.savefig(f"{OUTPUT_DIR}/box_{col}.png")
    plt.close()


# ===============================
# LOOP OVER ALL METRICS
# ===============================
print("📊 Generating plots for ALL metrics...")

for i, col in enumerate(num_cols):
    print(f"[{i+1}/{len(num_cols)}] {col}")
    plot_metric(col)

print("✅ All plots generated!")

# ===============================
# GRID OVERVIEW (FAST VISUAL)
# ===============================
print("📊 Generating overview grid...")

cols_per_fig = 9
rows_per_fig = 9
chunk_size = cols_per_fig * rows_per_fig

for i in range(0, len(num_cols), chunk_size):
    subset = num_cols[i:i+chunk_size]

    fig, axes = plt.subplots(rows_per_fig, cols_per_fig, figsize=(20, 20))
    axes = axes.flatten()

    for j, col in enumerate(subset):
        axes[j].hist(df[col].dropna(), bins=20)
        axes[j].set_title(col, fontsize=6)

    for k in range(j+1, len(axes)):
        axes[k].axis("off")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/grid_{i}.png")
    plt.close()

print("✅ Grid overview done")
