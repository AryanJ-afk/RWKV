# How to Run

This document describes the end-to-end pipeline for reproducing the experiments
in this thesis: from raw EDP wind turbine data through to model training and
evaluation.

## Prerequisites

- Python 3.10
- macOS with Apple Silicon (MPS) or Linux with CUDA (CPU also supported)
- Raw EDP 2016 dataset placed under `data/raw/`

## Environment Setup

Create and activate a fresh virtual environment, then install the pinned
dependencies:

```bash
rm -rf rwkvts-ad
python3.10 -m venv rwkvts-ad
source rwkvts-ad/bin/activate

python -m pip install --upgrade pip setuptools wheel
pip install -r requirements2.txt
```

Verify the environment:

```bash
python --version    # Python 3.10.x
pip --version
```

---

## Data Pipeline

The data must be processed through the following steps before model
training. Steps 1–8 are one-time preprocessing; step 9 is the training and
evaluation command and can be repeated with different parameters per experiment.

### Step 1 — Preprocess Each Turbine

Run the base preprocessing pipeline for each turbine. This applies imputation,
aggregation-mode selection (Avg + Std), and produces a single labelled CSV per
turbine in `data/processed/`.

```bash
python scripts/data_preprocessing_pipeline.py
```

Output: `data/processed/T01_dataset_with_labels.csv`, etc.

### Step 2 — Feature Selection (on one reference turbine)

Apply the variance and correlation filters to a single turbine's training data
to determine the final feature set. The selected features are written out to
a list file that will be reused for all other turbines in step 3.

```bash
python scripts/feature_selection.py \
  --input_file data/processed/t06_train_chrono.csv \
  --output_file data/processed/t06_dataset_with_labels_selected.csv \
  --feature_list_file data/processed/selected_features.txt \
  --summary_file data/processed/feature_selection_summary.txt \
  --std_threshold 0.01 \
  --corr_threshold 0.95 \
  --min_features 10
```

This produces 33 features starting from 83 raw columns.

### Step 3 — Apply Selected Features to All Turbines

Project all four turbines' data onto the feature set selected in step 2. Run the command below for all the turbines.

```bash
python scripts/apply_feature_list.py \
  --input_file data/processed/t01_dataset_with_labels.csv \
  --feature_list_file data/processed/selected_features.txt \
  --output_file data/processed/T01_dataset_selected.csv
```

### Step 4 — Chronological Train/Test Split

Split each turbine's data into train and test CSVs. The cut-off is positioned
`--padding_hours` before the first labelled anomaly, so pre-failure precursor
signatures cannot leak into the training set.

```bash
python scripts/train_test_split_chrono.py \
  --input_file data/processed/T01_dataset_selected.csv \
  --padding_hours 72 \
  --train_out data/processed/T01_train_chrono.csv \
  --test_out  data/processed/T01_test_chrono.csv
```

#### Optional — Split Test Data into Per-Failure Segments

For per-failure-type evaluation (Experiment 4), split the chronological test
CSV into one segment per failure event:

```bash
python scripts/split_failures_into_segments.py \
  --test_file  data/processed/T11_test_chrono.csv \
  --padding_days 4 \
  --output_dir data/processed/T11
```

### Step 5 — Align Train Data to a Common Window

For multi-turbine experiments, all turbines must contribute training data over
the same time window. This script truncates each turbine's training CSV to the
common interval (start and end shared across all inputs).

```bash
python scripts/align_train_data.py \
  --input data/processed/T01_train_chrono.csv \
  --input data/processed/T06_train_chrono.csv \
  --input data/processed/T07_train_chrono.csv \
  --input data/processed/T11_train_chrono.csv \
  --output_dir data/processed/aligned
```

### Step 6 — Add Turbine ID as a Feature

Append a one-hot encoded turbine identifier column to each train and test CSV, so the model can condition on turbine identity during multi-turbine training. This isn't necessary but can be experimented with.

```bash
python scripts/add_turbine_id_onehot.py --input_file data/processed/T01_train_chrono.csv --output_file data/processed/T01_train_id.csv --turbine_id T01
python scripts/add_turbine_id_onehot.py --input_file data/processed/T01_test_chrono.csv  --output_file data/processed/T01_test_id.csv  --turbine_id T01
```

### Step 7 — Convert CSVs to `.npy`

Convert the per-turbine CSVs to NumPy arrays expected by the data loaders.

```bash
python scripts/csv_to_npy.py 
```

This produces `T01_train.npy`, `T01_test.npy`, `T01_test_labels.npy`, etc., in
the per-turbine folders (e.g., `data/processed/T01/`).

### Step 8 — Merge Multi-Turbine Training Files (optional)

Combine the per-turbine `.npy` training files into the folder structure
expected by `MultiSegmentLoader`. The test files come from a single chosen
turbine (the one whose failures the model will be evaluated against).

```bash
python scripts/merge_multi_turbine_train.py \
  --train_files \
    data/processed/T01/T01_train.npy \
    data/processed/T06/T06_train.npy \
    data/processed/T07/T07_train.npy \
    data/processed/T11/T11_train.npy \
  --test_file        data/processed/T01/test.npy \
  --test_labels_file data/processed/T01/test_labels.npy \
  --output_dir       Anomaly_Detection/dataset/t06
```

The output folder (`Anomaly_Detection/dataset/t06`) becomes the `--root_path`
passed to `run.py` in the next step.

---

## Running Experiments

The model is launched via `Anomaly_Detection/run.py`. The same script is used
for every experiment; what changes is the data path, the `--data` flag, and a
few experiment-specific values such as `--anomaly_ratio` and `--min_run_length`.

### Baseline Run (Single-Turbine Training, e.g. Experiment 1)

```bash
python run.py \
  --task_name anomaly_detection \
  --is_training 1 \
  --model_id allcombined \
  --model RWKV4TS \
  --data T06 \
  --root_path ./dataset/T06 \
  --features M \
  --seq_len 50 \
  --enc_in 33 --dec_in 33 --c_out 33 \
  --d_model 64 --d_ff 64 --n_heads 4 --e_layers 1 \
  --batch_size 64 \
  --train_epochs 20 --patience 5 \
  --learning_rate 0.0001 \
  --anomaly_ratio 0.7 \
  --min_run_length 3 \
  --use_gpu False \
  --num_workers 0 \
  --turbine_id T06 \
  --feature_mode Avg+Std \
  --failure_window_hours 48 \
  --imputation_method time_linear_ffill_bfill
```

### Multi-Turbine Training (Experiments 2, 3 and onward)

Identical to the baseline above except:
- `--data Multi` routes through `MultiSegmentLoader` (boundary-safe windowing).
- `--anomaly_ratio` is recomputed for the multi-turbine training pool size.
- `--min_run_length 1` disables the local-support filter (Experiment 5 only).

```bash
python run.py \
  --task_name anomaly_detection \
  --is_training 1 \
  --model_id allcombined \
  --model RWKV4TS \
  --data Multi \
  --root_path ./dataset/T06 \
  --features M \
  --seq_len 50 \
  --enc_in 33 --dec_in 33 --c_out 33 \
  --d_model 64 --d_ff 64 --n_heads 4 --e_layers 1 \
  --batch_size 64 \
  --train_epochs 20 --patience 5 \
  --learning_rate 0.0001 \
  --anomaly_ratio 0.5 \
  --min_run_length 1 \
  --use_gpu False \
  --num_workers 0 \
  --turbine_id T06 \
  --feature_mode Avg+Std \
  --failure_window_hours 48 \
  --imputation_method time_linear_ffill_bfill
```

### Multi-Seed Protocol

All reported metrics are computed across five independent training runs with
seeds `{0, 1, 2, 3, 4}`. The seed is set in `run.py` at the top of the file;
edit the value, run, and repeat. Each run appends one row to
`results/experiment_log.csv`.

---

## Output Locations

| What | Where |
|---|---|
| Per-experiment metrics | `Anomaly_Detection/results/experiment_log.csv` |
| Trained model checkpoints | `Anomaly_Detection/checkpoints/<setting>/` |
| Per-experiment text summary | `Anomaly_Detection/result_anomaly_detection.txt` |
| codecarbon emissions output | `Anomaly_Detection/results/emissions.csv` |
| Saved anomaly score arrays (if enabled) | `Anomaly_Detection/test_results/<setting>/` |

