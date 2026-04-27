# AutoDrift: Adaptive Concept Drift Detection & Adaptation Framework

> A domain-agnostic framework that monitors deployed ML models, detects concept
> drift using multiple statistical detectors, triggers intelligent retraining with
> rollback, and visualises the entire lifecycle in a real-time Streamlit dashboard.

---

## How It Works

```
1. Dataset loaded (CIC-IDS-2017 or INSECTS)
2. Auto-preprocessing: missing values, encoding, normalisation
3. Baseline Random Forest trained on first portion
4. Remaining data streamed instance by instance
5. Three detectors run simultaneously: ADWIN, DDM (KSWIN), OASW
6. On drift → retrain on sliding window → checkpoint old model
7. If new model worse → automatic rollback
8. Everything visualised on a Streamlit dashboard
```

---

## Project Structure

```
AutoDrift/
│
├── app.py                  ← Streamlit dashboard (3 tabs)
│
├── core/
│   ├── __init__.py         ← Package exports
│   ├── preprocessor.py     ← Cleans dataset, encodes, normalises
│   ├── trainer.py          ← Trains baseline Random Forest
│   ├── stream.py           ← StreamDataset + StreamSimulator
│   ├── detectors.py        ← OASW + ADWIN + DDM (KSWIN)
│   ├── retrainer.py        ← Sliding window retraining + rollback
│   ├── versioner.py        ← Checkpoint + rollback + JSON manifest
│   └── metrics.py          ← DSS + comparison table + detection latency
│
├── notebooks/
│   ├── 1-Preprocessing.py
│   ├── 2-Static_Baseline.py
│   ├── 3-Drift_Detection.py
│   ├── 4-Adaptive_Retraining.py
│   └── 5-Cross_Domain_Validation.py
│
├── data/
│   ├── cicids2017/         ← Place CIC-IDS-2017 CSVs here
│   └── insects/            ← Auto-downloaded via river.datasets
│
├── model_versions/         ← Model checkpoints (.pkl) + versions.json
├── rebuild_artifacts.py    ← Regenerate processed CSVs + baseline models
├── verify_run.py           ← Quick sanity check (100 samples)
└── README.md
```

---

## Setup & Data Preparation

1. **Install Dependencies**
   ```bash
   pip install -r ../requirements.txt
   ```

2. **Acquire CIC-IDS-2017 Data**
   - Download the `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` file (or the full zip) from the [Official CIC website](https://www.unb.ca/cic/datasets/ids-2017.html) or [Kaggle](https://www.kaggle.com/datasets/cicdataset/cicids2017).
   - Place the CSV in `AutoDrift/data/cicids2017/`.

3. **Generate Artifacts**
   ```bash
   python rebuild_artifacts.py
   ```
   This script will:
   - Load raw data.
   - Preprocess and save `processed_*.csv` streams (ignored by Git).
   - Train baseline models and save `best_model_*.pkl` (ignored by Git).

4. **Launch Dashboard**
   ```bash
   streamlit run app.py
   ```

---

## Dashboard Tabs

| Tab | Content |
|-----|---------|
| **📡 Live Monitor** | Real-time streaming accuracy chart, drift markers, prediction badges, event log |
| **📊 Detector Comparison** | DSS table, per-detector accuracy trajectories, drift count bar chart |
| **🗂️ Model Versions** | Checkpoint table, accuracy bar chart, drift timeline, retrain log |

---

## License

MIT
