"""
Align multiple per-turbine train CSVs to a common time window.

Computes [latest_start, earliest_end] across all inputs (= the time range of the
shortest input), then truncates each input to that window. Prevents temporal
leakage when pooling fleet training data across turbines whose chronological
splits end at different times.

Usage:
    python scripts/align_train_windows.py \
        --input data/processed/T01_train_chrono.csv \
        --input data/processed/T06_train_chrono.csv \
        --input data/processed/T07_train_chrono.csv \
        --input data/processed/T11_train_chrono.csv \
        --output_dir data/processed/aligned
"""
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True,
                    help="Per-turbine train CSV (repeat for each turbine)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--suffix", default="_aligned",
                    help="Suffix appended to each output filename")
    args = ap.parse_args()

    if len(args.input) < 2:
        raise SystemExit("Need at least 2 input files to align.")

    loaded = []
    for path in args.input:
        df = pd.read_csv(path)
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df = df.sort_values("Timestamp").reset_index(drop=True)
        loaded.append((path, df))
        print(f"  {Path(path).name}: {len(df):>7} rows  "
              f"[{df['Timestamp'].min()} .. {df['Timestamp'].max()}]")

    # Common window = intersection of all input ranges
    latest_start = max(df["Timestamp"].min() for _, df in loaded)
    earliest_end = min(df["Timestamp"].max() for _, df in loaded)

    print(f"\nCommon window: [{latest_start} .. {earliest_end}]")
    if latest_start >= earliest_end:
        raise SystemExit("No overlap between inputs. Check your data.")

    # Identify which input defined the bounds (for sanity-printing)
    shortest_by_end = min(loaded, key=lambda x: x[1]["Timestamp"].max())[0]
    latest_start_from = max(loaded, key=lambda x: x[1]["Timestamp"].min())[0]
    print(f"  earliest_end set by: {Path(shortest_by_end).name}")
    print(f"  latest_start set by: {Path(latest_start_from).name}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print()
    for path, df in loaded:
        mask = (df["Timestamp"] >= latest_start) & (df["Timestamp"] <= earliest_end)
        sliced = df[mask].reset_index(drop=True)
        out_path = out_dir / (Path(path).stem + args.suffix + ".csv")
        sliced.to_csv(out_path, index=False)
        print(f"  -> {out_path.name}: {len(sliced):>7} rows  "
              f"[{sliced['Timestamp'].min()} .. {sliced['Timestamp'].max()}]")


if __name__ == "__main__":
    main()