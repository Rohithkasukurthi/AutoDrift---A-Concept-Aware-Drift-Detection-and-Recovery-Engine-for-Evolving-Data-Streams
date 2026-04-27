"""
Notebook 5 — Cross-Domain Validation
======================================
Runs the same adaptive pipeline on both INSECTS and CIC-IDS-2017 to
prove the framework is domain-agnostic. Compares final accuracy,
drift counts, retrains, and rollbacks across domains.

Usage:
    python notebooks/5-Cross_Domain_Validation.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import joblib

from core.detectors import ADWINDetector, DDMDetector, OASWDetector
from core.retrainer import AdaptiveRetrainer
from core.versioner import Versioner
from core.metrics import drift_severity_score, detector_comparison_table

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..")


def run_pipeline(df, model, domain, v_dir):
    label_col = "Label" if "Label" in df.columns else df.columns[-1]
    feature_cols = [c for c in df.columns if c != label_col]
    detectors = [ADWINDetector(), DDMDetector(), OASWDetector()]
    retrainer = AdaptiveRetrainer(model, buffer_size=4320)
    versioner = Versioner(save_dir=v_dir)

    drift_events = {d.name: [] for d in detectors}
    n_retrains, n_rollbacks, correct, last_retrain = 0, 0, 0, -200
    n = len(df)

    for i in range(n):
        row = df.iloc[i]
        x = row[feature_cols].values.astype(np.float32)
        y_true = int(row[label_col])
        y_pred = int(retrainer.model.predict(x.reshape(1, -1))[0])
        error = float(y_pred != y_true)
        correct += 1 - int(error)
        retrainer.add_sample(x, y_true)

        drift_fired, trig = False, None
        for d in detectors:
            d.update(error)
            if d.is_drift():
                drift_events[d.name].append(i)
                if not drift_fired:
                    drift_fired, trig = True, d.name

        if drift_fired and (i - last_retrain) >= 200:
            ok, _ = retrainer.retrain(versioner, i, trig, domain)
            n_retrains += 1
            if not ok:
                n_rollbacks += 1
            for d in detectors:
                d.reset()
            last_retrain = i

    final_acc = correct / n
    return {
        "domain": domain, "samples": n, "final_accuracy": round(final_acc, 4),
        "retrains": n_retrains, "rollbacks": n_rollbacks,
        "drift_events": {k: len(v) for k, v in drift_events.items()},
        "dss": {k: drift_severity_score(v, n) for k, v in drift_events.items()},
    }


def main():
    results = []
    configs = [
        ("INSECTS", "processed_insects_stream.csv", "model_versions/best_model_insects.pkl", "model_versions/insects_abrupt"),
        ("CIC-IDS-2017", "processed_cic_stream.csv", "model_versions/best_model_cic.pkl", "model_versions/cic"),
    ]

    for domain, stream, model_path, v_dir in configs:
        sp = os.path.join(OUTPUT_DIR, stream)
        mp = os.path.join(OUTPUT_DIR, model_path)
        if os.path.exists(sp) and os.path.exists(mp):
            print(f"Running {domain} ...")
            r = run_pipeline(pd.read_csv(sp), joblib.load(mp), domain, os.path.join(OUTPUT_DIR, v_dir))
            results.append(r)
            print(f"  [OK] {domain}: acc={r['final_accuracy']}, retrains={r['retrains']}, rollbacks={r['rollbacks']}")
        else:
            print(f"[!]  {domain} artifacts missing.")

    if results:
        print(f"\n{'=' * 60}")
        print("Cross-Domain Comparison")
        print("=" * 60)
        summary = pd.DataFrame(results)
        print(summary.to_string(index=False))
        print(f"\n[OK] Same pipeline works unchanged across {len(results)} domain(s).")


if __name__ == "__main__":
    main()
