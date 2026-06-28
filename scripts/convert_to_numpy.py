import pandas as pd
import numpy as np
import os

train_df = pd.read_csv("data/processed/aligned/T01_train_chrono_aligned.csv") # Or the chrono if not using ID
test_df = pd.read_csv("data/processed/T01_test_chrono.csv")

# drop timestamp
train_data = train_df.drop(columns=["Timestamp", "failure"]).values
test_data = test_df.drop(columns=["Timestamp", "failure"]).values

# labels only for test
test_labels = test_df["failure"].values

print("Train shape:", train_data.shape)
print("Test shape:", test_data.shape)
print("Labels shape:", test_labels.shape)

os.makedirs("data/processed/T01", exist_ok=True)

np.save("data/processed/T01/T01_train.npy", train_data)
np.save("data/processed/T01/test.npy", test_data)
np.save("data/processed/T01/test_labels.npy", test_labels)

print("Saved numpy files")