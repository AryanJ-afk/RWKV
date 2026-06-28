# scripts/combine_test_by_dates.py
"""
Slice per-turbine test CSVs by date range and merge into one test set (npy).

Each --turbine takes 4 values:
    NAME  csv_path  START_DATE  END_DATE
Dates are inclusive on both ends (YYYY-MM-DD).

Example:
    python scripts/combine_test_by_dates.py \\
        --turbine T06 data/processed/T06_test_id.csv 2016-04-06 2016-12-31 \\
        --turbine T11 data/processed/T11_test_id.csv 2016-01-01 2016-04-30 \\
        --output_dir data/processed/GENERATOR_combined
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def slice_one(name, csv_path, start_date, end_date):
    df = pd.read_csv(csv_path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    tz = df["Timestamp"].dt.tz
    start = pd.Timestamp(start_date, tz=tz)
    end = pd.Timestamp(end_date, tz=tz) + pd.Timedelta(days=1)  # inclusive end-day

    mask = (df["Timestamp"] >= start) & (df["Timestamp"] < end)
    sliced = df[mask].reset_index(drop=True)

    n_kept = len(sliced)
    n_pos = int(sliced["failure"].sum())
    print(f"  {name}: {len(df)} -> {n_kept} rows ({n_pos} positives)  [{start_date} .. {end_date}]")

    if n_kept == 0:
        return None, None

    features = sliced.drop(columns=["Timestamp", "failure"]).values
    labels = sliced["failure"].values
    return features, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--turbine", action="append", nargs=4, required=True,
        metavar=("NAME", "CSV", "START", "END"),
        help="Per turbine: name csv_path YYYY-MM-DD YYYY-MM-DD",
    )
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    test_chunks, label_chunks = [], []
    feature_count = None

    for name, csv_path, start, end in args.turbine:
        features, labels = slice_one(name, csv_path, start, end)
        if features is None:
            print(f"  {name}: skipped (empty)")
            continue

        if feature_count is None:
            feature_count = features.shape[1]
        elif features.shape[1] != feature_count:
            raise ValueError(
                f"Feature count mismatch on {name}: {features.shape[1]} vs {feature_count}"
            )

        test_chunks.append(features)
        label_chunks.append(labels)

    if not test_chunks:
        raise SystemExit("No data after slicing — check your date ranges.")

    merged_test = np.concatenate(test_chunks, axis=0)
    merged_labels = np.concatenate(label_chunks, axis=0)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "test.npy", merged_test)
    np.save(out / "test_labels.npy", merged_labels)

    print(f"\nMerged: {merged_test.shape}  positives={int(merged_labels.sum())}")
    print(f"Saved: {out}/test.npy, {out}/test_labels.npy")


if __name__ == "__main__":
    main()