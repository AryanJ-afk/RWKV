# split_failures_into_segments.py
import pandas as pd
import numpy as np
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--test_file", type=str, required=True,
                    help="CSV with Timestamp + sensor cols + failure column")
parser.add_argument("--padding_days", type=int, default=7,
                    help="Days of context before each failure")
parser.add_argument("--label_col", type=str, default="failure")
parser.add_argument("--output_dir", type=str, required=True)
args = parser.parse_args()

df = pd.read_csv(args.test_file)
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

os.makedirs(args.output_dir, exist_ok=True)
sensor_cols = [c for c in df.columns if c not in ("Timestamp", args.label_col)]

# --- Find contiguous runs of label==1 (each run = one failure event) ---
labels = df[args.label_col].values.astype(int)
edges = np.diff(np.concatenate(([0], labels, [0])))
run_starts = np.where(edges == 1)[0]
run_ends   = np.where(edges == -1)[0] - 1   # inclusive last index of each run

if len(run_starts) == 0:
    raise ValueError("No anomaly runs (label==1) found in the test file.")

print(f"Found {len(run_starts)} failure events.\n")

# --- Build one segment per run ---
written = 0
for i, end_idx in enumerate(run_ends, start=1):
    F = df.loc[end_idx, "Timestamp"]                  # last labeled-1 timestamp
    start = F - pd.Timedelta(days=args.padding_days)

    seg = df[(df["Timestamp"] >= start) & (df["Timestamp"] <= F)].copy()
    if seg.empty:
        print(f"  [skip] event {i} ({F}): no data in window")
        continue

    sensors = seg[sensor_cols].values.astype(np.float32)
    labs    = seg[args.label_col].values.astype(np.int64)

    tag = f"F{i:02d}_{F.strftime('%Y%m%d')}"
    np.save(os.path.join(args.output_dir, f"test_{tag}.npy"), sensors)
    np.save(os.path.join(args.output_dir, f"test_{tag}_labels.npy"), labs)

    print(f"  [ok]   {tag}: {len(seg)} rows  "
          f"({seg['Timestamp'].min()} → {seg['Timestamp'].max()})  "
          f"anomalies={labs.sum()}")
    written += 1

print(f"\nDone. {written} segments written to {args.output_dir}")