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

## Setup

```bash
pip install -r requirements.txt
```

**Python 3.8+** required. Key dependencies: `river`, `scikit-learn`, `streamlit`, `pandas`, `numpy`, `matplotlib`, `joblib`.

---

## Quick Start

### 1. Generate Artifacts
```bash
cd AutoDrift
python rebuild_artifacts.py
```
Or run notebooks in order:
```bash
python notebooks/1-Preprocessing.py
python notebooks/2-Static_Baseline.py
```

### 2. Launch Dashboard
```bash
streamlit run app.py
```

### 3. Run Full Pipeline
```bash
python notebooks/4-Adaptive_Retraining.py
python notebooks/5-Cross_Domain_Validation.py
```

---

## Dashboard Tabs

| Tab | Content |
|-----|---------|
| **📡 Live Monitor** | Real-time streaming accuracy chart, drift markers, prediction badges, event log |
| **📊 Detector Comparison** | DSS table, per-detector accuracy trajectories, drift count bar chart |
| **🗂️ Model Versions** | Checkpoint table, accuracy bar chart, drift timeline, retrain log |

---

## Drift Detectors

| Detector | Type | Strengths |
|----------|------|-----------|
| **OASW** | Custom sliding window | Tuned for network data; dual warning + drift thresholds |
| **ADWIN** | Adaptive windowing | Fast response; statistical guarantees |
| **DDM (KSWIN)** | KS-test windowing | Non-parametric; robust to non-Gaussian streams |

---

## Datasets

| Dataset | Domain | Drift Type |
|---------|--------|------------|
| **CIC-IDS-2017** | Network intrusion | Covariate (evolving attacks) |
| **INSECTS** | Insect sensor streams | Abrupt, Gradual, Incremental |

---

## License

MIT
