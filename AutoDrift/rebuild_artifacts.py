"""
rebuild_artifacts.py
=====================
Regenerate processed stream CSVs and baseline model checkpoints.

Run this once before launching the dashboard:
    cd AutoDrift
    python rebuild_artifacts.py
"""

import sys, os
sys.path.insert(0, os.path.abspath("."))

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

from core.preprocessor import InsectsPreprocessor


def rebuild():
    print("=" * 50)
    print("Rebuilding AutoDrift Artifacts")
    print("=" * 50)

    os.makedirs("model_versions", exist_ok=True)

    # ── INSECTS ────────────────────────────────────────
    print("\n[1/2] Processing INSECTS ...")
    prep = InsectsPreprocessor(variant="abrupt_balanced", train_fraction=0.3)
    X_train, y_train, X_stream, y_stream = prep.load_and_preprocess()

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    train_acc = float(np.mean(model.predict(X_train) == y_train))

    stream_df = pd.DataFrame(X_stream)
    stream_df["Label"] = y_stream
    stream_df.to_csv("processed_insects_stream.csv", index=False)
    joblib.dump(model, "model_versions/best_model_insects.pkl")

    print(f"  Train: {len(y_train):,} samples | Stream: {len(y_stream):,} samples")
    print(f"  Training accuracy: {train_acc:.4f}")
    print(f"  [OK] processed_insects_stream.csv")
    print(f"  [OK] model_versions/best_model_insects.pkl")

    # ── CIC-IDS-2017 (if data available) ──────────────
    print("\n[2/2] Processing CIC-IDS-2017 ...")
    cic_dirs = ["data/cicids2017", "data/CIC-IDS-2017", "../data/CIC-IDS-2017"]
    cic_file = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    csv_path = None

    for d in cic_dirs:
        candidate = os.path.join(d, cic_file)
        if os.path.exists(candidate):
            csv_path = candidate
            break

    if csv_path:
        from core.preprocessor import CICPreprocessor
        df = pd.read_csv(csv_path, low_memory=False)
        prep_cic = CICPreprocessor(scale=True)
        X, y = prep_cic.fit_transform(df)

        split = int(len(X) * 0.2)
        model_cic = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        model_cic.fit(X[:split], y[:split])

        stream_cic = pd.DataFrame(X[split:])
        stream_cic["Label"] = y[split:]
        stream_cic.to_csv("processed_cic_stream.csv", index=False)
        joblib.dump(model_cic, "model_versions/best_model_cic.pkl")
        print(f"  [OK] processed_cic_stream.csv")
        print(f"  [OK] model_versions/best_model_cic.pkl")
    else:
        print("  [!]  CIC-IDS-2017 raw data not found. Skipping.")
        print("  Place CSVs in data/cicids2017/ to enable CIC support.")

    print("\n" + "=" * 50)
    print("Done. Launch dashboard:  streamlit run app.py")
    print("=" * 50)


if __name__ == "__main__":
    rebuild()
