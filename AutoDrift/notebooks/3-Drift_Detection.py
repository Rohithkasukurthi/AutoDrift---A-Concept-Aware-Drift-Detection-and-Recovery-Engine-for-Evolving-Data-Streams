"""
Notebook 3 — Drift Detection
==============================
Streams data through all 3 detectors simultaneously (ADWIN, DDM/KSWIN, OASW)
without any retraining — purely monitoring which detectors fire and when.

Outputs:
  - Per-detector drift event counts
  - DSS (Drift Severity Score) comparison table
  - Accuracy degradation timeline

Usage:
    python notebooks/3-Drift_Detection.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import joblib

from core.detectors import ADWINDetector, DDMDetector, OASWDetector
from core.metrics import drift_severity_score, detector_comparison_table

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..")


def detect_drifts(df, model, domain_name):
    """
    Stream data through all 3 detectors and log drift events.
    No retraining is performed — this isolates detector behaviour.
    """
    print(f"\n{'=' * 60}")
    print(f"{domain_name} — Drift Detection (No Retraining)")
    print("=" * 60)

    label_col = "Label" if "Label" in df.columns else df.columns[-1]
    feature_cols = [c for c in df.columns if c != label_col]

    detectors = {
        "ADWIN": ADWINDetector(),
        "KSWIN (DDM)": DDMDetector(),
        "OASW": OASWDetector(),
    }
    drift_events = {name: [] for name in detectors}

    correct = 0
    n = len(df)
    accuracy_log = []

    for i in range(n):
        row = df.iloc[i]
        x = row[feature_cols].values.astype(np.float32).reshape(1, -1)
        y_true = int(row[label_col])

        y_pred = int(model.predict(x)[0])
        error = float(y_pred != y_true)

        correct += 1 - int(error)
        acc = correct / (i + 1)
        accuracy_log.append(acc)

        for det_name, det_obj in detectors.items():
            det_obj.update(error)
            if det_obj.is_drift():
                drift_events[det_name].append(i)
                det_obj.reset()

        if i > 0 and i % 2000 == 0:
            print(f"  Sample {i:>6,} | acc={acc:.4f} | "
                  f"drifts={{{', '.join(f'{k}: {len(v)}' for k, v in drift_events.items())}}}")

    # --- Results ---
    print(f"\n  Final accuracy (no adaptation): {accuracy_log[-1]:.4f}")
    print(f"\n  Drift Events per Detector:")
    for det_name, events in drift_events.items():
        dss = drift_severity_score(events, n)
        print(f"    {det_name:<15} : {len(events):>4} events  |  DSS = {dss:.6f}")

    # Build comparison table
    cmp_data = {}
    for det_name in detectors:
        cmp_data[det_name] = {
            "drift_points": drift_events[det_name],
            "final_accuracy": accuracy_log[-1],
            "n_retrains": 0,
            "total_instances": n,
        }
    cmp_df = detector_comparison_table(cmp_data)
    print(f"\n  Comparison Table:\n{cmp_df.to_string()}\n")

    return drift_events, accuracy_log


def main():
    # INSECTS
    insects_stream = os.path.join(OUTPUT_DIR, "processed_insects_stream.csv")
    insects_model = os.path.join(OUTPUT_DIR, "model_versions", "best_model_insects.pkl")

    if os.path.exists(insects_stream) and os.path.exists(insects_model):
        df_insects = pd.read_csv(insects_stream)
        model_insects = joblib.load(insects_model)
        detect_drifts(df_insects, model_insects, "INSECTS")
    else:
        print("[!]  INSECTS artifacts missing. Run notebooks 1 & 2 first.")

    # CIC-IDS-2017
    cic_stream = os.path.join(OUTPUT_DIR, "processed_cic_stream.csv")
    cic_model = os.path.join(OUTPUT_DIR, "model_versions", "best_model_cic.pkl")

    if os.path.exists(cic_stream) and os.path.exists(cic_model):
        df_cic = pd.read_csv(cic_stream)
        model_cic = joblib.load(cic_model)
        detect_drifts(df_cic, model_cic, "CIC-IDS-2017")
    else:
        print("\n[!]  CIC-IDS-2017 artifacts missing. Run notebooks 1 & 2 first.")


if __name__ == "__main__":
    main()
    print("\n" + "=" * 60)
    print("Drift detection analysis complete.")
    print("=" * 60)
