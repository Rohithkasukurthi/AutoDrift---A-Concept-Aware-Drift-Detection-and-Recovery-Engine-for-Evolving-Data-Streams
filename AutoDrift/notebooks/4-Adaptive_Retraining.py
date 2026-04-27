"""
Notebook 4 — Adaptive Retraining
==================================
Full adaptive pipeline: detect -> retrain -> rollback.

Usage:
    python notebooks/4-Adaptive_Retraining.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import joblib

from core.detectors import ADWINDetector, DDMDetector, OASWDetector
from core.retrainer import AdaptiveRetrainer
from core.versioner import Versioner
from core.metrics import drift_severity_score

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..")


def run_adaptive_pipeline(df, model, domain_name, versions_dir):
    print(f"\n{'=' * 60}")
    print(f"{domain_name} — Adaptive Pipeline")
    print("=" * 60)

    label_col = "Label" if "Label" in df.columns else df.columns[-1]
    feature_cols = [c for c in df.columns if c != label_col]

    detectors = [ADWINDetector(), DDMDetector(), OASWDetector()]
    retrainer = AdaptiveRetrainer(model, buffer_size=4320)
    versioner = Versioner(save_dir=versions_dir)

    drift_events = {det.name: [] for det in detectors}
    retrain_events, rollback_events = [], []
    correct, last_retrain_at = 0, -200
    accuracy_log = []

    for i in range(len(df)):
        row = df.iloc[i]
        x = row[feature_cols].values.astype(np.float32)
        y_true = int(row[label_col])
        y_pred = int(retrainer.model.predict(x.reshape(1, -1))[0])
        error = float(y_pred != y_true)
        correct += 1 - int(error)
        acc = correct / (i + 1)
        accuracy_log.append(acc)
        retrainer.add_sample(x, y_true)

        drift_fired, triggering_det = False, None
        for det in detectors:
            det.update(error)
            if det.is_drift():
                drift_events[det.name].append(i)
                if not drift_fired:
                    drift_fired, triggering_det = True, det.name

        if drift_fired and (i - last_retrain_at) >= 200:
            accepted, new_acc = retrainer.retrain(versioner, i, triggering_det, domain_name)
            retrain_events.append({"sample": i, "detector": triggering_det,
                                   "accepted": accepted, "accuracy": round(new_acc, 4)})
            if not accepted:
                rollback_events.append(i)
            for det in detectors:
                det.reset()
            last_retrain_at = i

        if i > 0 and i % 2000 == 0:
            print(f"  Sample {i:>6,} | acc={acc:.4f} | retrains={len(retrain_events)}")

    print(f"\n  Final accuracy: {accuracy_log[-1]:.4f}")
    print(f"  Retrains: {len(retrain_events)} | Rollbacks: {len(rollback_events)}")
    for det_name, events in drift_events.items():
        dss = drift_severity_score(events, len(df))
        print(f"    {det_name:<15}: {len(events)} events | DSS={dss:.6f}")
    for evt in retrain_events:
        status = "[OK]" if evt["accepted"] else "[ROLLBACK]"
        print(f"    {status} Sample {evt['sample']} | {evt['detector']} | acc={evt['accuracy']:.4f}")

    return accuracy_log, retrain_events


def main():
    for name, stream, model_path, v_dir in [
        ("INSECTS", "processed_insects_stream.csv", "model_versions/best_model_insects.pkl", "model_versions/insects_abrupt"),
        ("CIC-IDS-2017", "processed_cic_stream.csv", "model_versions/best_model_cic.pkl", "model_versions/cic"),
    ]:
        sp = os.path.join(OUTPUT_DIR, stream)
        mp = os.path.join(OUTPUT_DIR, model_path)
        if os.path.exists(sp) and os.path.exists(mp):
            run_adaptive_pipeline(pd.read_csv(sp), joblib.load(mp), name, os.path.join(OUTPUT_DIR, v_dir))
        else:
            print(f"[!]  {name} artifacts missing. Run notebooks 1 & 2 first.")

if __name__ == "__main__":
    main()
    print("\nAdaptive retraining complete.")
