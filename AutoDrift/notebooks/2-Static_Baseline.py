"""
Notebook 2 — Static Baseline Model
====================================
Trains a baseline Random Forest on the initial training split and
evaluates it on the held-out stream portion (without any drift adaptation).

This establishes the "no-drift-handling" baseline that the adaptive
pipeline later improves upon.

Usage:
    python notebooks/2-Static_Baseline.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report

from core.preprocessor import InsectsPreprocessor
from core.trainer import Trainer

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..")


def train_insects_baseline():
    """Train and evaluate a static baseline on INSECTS."""
    print("=" * 60)
    print("INSECTS — Static Baseline (Random Forest)")
    print("=" * 60)

    prep = InsectsPreprocessor(variant="abrupt_balanced", train_fraction=0.3)
    X_train, y_train, X_stream, y_stream = prep.load_and_preprocess()

    model, train_acc = Trainer.train_baseline(X_train, y_train, n_estimators=100)
    print(f"  Training accuracy: {train_acc:.4f}")

    # Evaluate on the stream (without any drift adaptation)
    y_pred = model.predict(X_stream)
    static_acc = accuracy_score(y_stream, y_pred)
    print(f"  Static stream accuracy (no adaptation): {static_acc:.4f}")
    print(f"\n  Classification Report (stream):")
    print(classification_report(y_stream, y_pred, zero_division=0))

    # Save model checkpoint
    os.makedirs(os.path.join(OUTPUT_DIR, "model_versions"), exist_ok=True)
    model_path = os.path.join(OUTPUT_DIR, "model_versions", "best_model_insects.pkl")
    joblib.dump(model, model_path)
    print(f"  [OK] Model saved -> {model_path}")

    return model, static_acc


def train_cic_baseline():
    """Train and evaluate a static baseline on CIC-IDS-2017 (if data available)."""
    print("\n" + "=" * 60)
    print("CIC-IDS-2017 — Static Baseline (Random Forest)")
    print("=" * 60)

    stream_path = os.path.join(OUTPUT_DIR, "processed_cic_stream.csv")
    if not os.path.exists(stream_path):
        # Try fallback
        fallback = os.path.join(OUTPUT_DIR, "..", "processed_test_stream.csv")
        if os.path.exists(fallback):
            stream_path = fallback
        else:
            print("  [!]  No CIC data found. Run 1-Preprocessing.py first.")
            return None, 0.0

    df = pd.read_csv(stream_path)
    label_col = "Label" if "Label" in df.columns else df.columns[-1]
    feature_cols = [c for c in df.columns if c != label_col]

    # Use the first 20% as training, rest as stream
    split = int(len(df) * 0.2)
    X_train = df[feature_cols].iloc[:split].values.astype(np.float32)
    y_train = df[label_col].iloc[:split].values
    X_stream = df[feature_cols].iloc[split:].values.astype(np.float32)
    y_stream = df[label_col].iloc[split:].values

    model, train_acc = Trainer.train_baseline(X_train, y_train, n_estimators=100)
    print(f"  Training accuracy: {train_acc:.4f}")

    y_pred = model.predict(X_stream)
    static_acc = accuracy_score(y_stream, y_pred)
    print(f"  Static stream accuracy (no adaptation): {static_acc:.4f}")
    print(f"\n  Classification Report (stream):")
    print(classification_report(y_stream, y_pred, zero_division=0))

    model_path = os.path.join(OUTPUT_DIR, "model_versions", "best_model_cic.pkl")
    joblib.dump(model, model_path)
    print(f"  [OK] Model saved -> {model_path}")

    return model, static_acc


if __name__ == "__main__":
    train_insects_baseline()
    train_cic_baseline()
    print("\n" + "=" * 60)
    print("Static baselines complete.")
    print("=" * 60)
