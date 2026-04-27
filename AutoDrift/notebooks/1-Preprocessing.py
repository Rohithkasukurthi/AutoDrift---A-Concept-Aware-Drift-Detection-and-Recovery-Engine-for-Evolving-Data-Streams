"""
Notebook 1 — Data Preprocessing
=================================
Loads and preprocesses both datasets:
  - INSECTS (via river.datasets)
  - CIC-IDS-2017 (from CSV, if available)

Exports processed stream CSVs and shows data summaries.

Usage:
    python notebooks/1-Preprocessing.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from core.preprocessor import CICPreprocessor, InsectsPreprocessor

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..")


def preprocess_insects():
    """Load INSECTS dataset, preprocess, export stream CSV."""
    print("=" * 60)
    print("INSECTS Dataset — Preprocessing")
    print("=" * 60)

    prep = InsectsPreprocessor(variant="abrupt_balanced", train_fraction=0.3)
    X_train, y_train, X_stream, y_stream = prep.load_and_preprocess()

    print(f"\n  Classes:         {list(prep.label_encoder.classes_)}")
    print(f"  Training set:    {X_train.shape[0]:,} samples × {X_train.shape[1]} features")
    print(f"  Stream set:      {X_stream.shape[0]:,} samples")
    print(f"  Class distribution (train): {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"  Class distribution (stream): {dict(zip(*np.unique(y_stream, return_counts=True)))}")

    # Export processed stream
    stream_df = pd.DataFrame(X_stream)
    stream_df["Label"] = y_stream
    out_path = os.path.join(OUTPUT_DIR, "processed_insects_stream.csv")
    stream_df.to_csv(out_path, index=False)
    print(f"\n  [OK] Exported -> {out_path}")

    return X_train, y_train, X_stream, y_stream


def preprocess_cic():
    """Load CIC-IDS-2017 dataset, preprocess, export stream CSV."""
    print("\n" + "=" * 60)
    print("CIC-IDS-2017 Dataset — Preprocessing")
    print("=" * 60)

    # Search for the data directory
    search_paths = [
        os.path.join(OUTPUT_DIR, "data", "cicids2017"),
        os.path.join(OUTPUT_DIR, "data", "CIC-IDS-2017"),
        os.path.join(OUTPUT_DIR, "..", "data", "CIC-IDS-2017"),
    ]
    data_dir = None
    for p in search_paths:
        if os.path.exists(p):
            data_dir = p
            break

    if data_dir is None:
        print("  [!]  CIC-IDS-2017 raw data not found.")
        print("  Place CSV files in: data/cicids2017/")

        # Fallback: use existing processed_test_stream.csv if available
        fallback = os.path.join(OUTPUT_DIR, "..", "processed_test_stream.csv")
        if os.path.exists(fallback):
            print(f"  Using fallback: {fallback}")
            df = pd.read_csv(fallback)
            print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")
            train_frac = 0.2
            split = int(len(df) * train_frac)

            out_path = os.path.join(OUTPUT_DIR, "processed_cic_stream.csv")
            df.iloc[split:].to_csv(out_path, index=False)
            print(f"  [OK] Exported (fallback) -> {out_path}")
            return df.iloc[:split], df.iloc[split:]
        else:
            print("  No fallback data available. Skipping CIC preprocessing.")
            return None, None

    # Full CIC preprocessing
    target_file = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    csv_path = os.path.join(data_dir, target_file)
    if not os.path.exists(csv_path):
        print(f"  [!]  Target CSV not found: {csv_path}")
        return None, None

    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")

    prep = CICPreprocessor(scale=True)
    X, y = prep.fit_transform(df)

    train_frac = 0.2
    split = int(len(X) * train_frac)
    X_train, y_train = X[:split], y[:split]
    X_stream, y_stream = X[split:], y[split:]

    print(f"  Training set:    {X_train.shape[0]:,} samples × {X_train.shape[1]} features")
    print(f"  Stream set:      {X_stream.shape[0]:,} samples")
    print(f"  Attack %% (stream): {100 * y_stream.mean():.1f}%")

    stream_df = pd.DataFrame(X_stream)
    stream_df["Label"] = y_stream
    out_path = os.path.join(OUTPUT_DIR, "processed_cic_stream.csv")
    stream_df.to_csv(out_path, index=False)
    print(f"\n  [OK] Exported -> {out_path}")

    return (X_train, y_train), (X_stream, y_stream)


if __name__ == "__main__":
    preprocess_insects()
    preprocess_cic()
    print("\n" + "=" * 60)
    print("All preprocessing complete.")
    print("=" * 60)
