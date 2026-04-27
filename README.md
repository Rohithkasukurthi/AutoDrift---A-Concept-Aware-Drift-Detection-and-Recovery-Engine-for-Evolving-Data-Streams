# Adaptive Concept Drift Detection & Adaptation Framework

> A domain-agnostic framework that continuously monitors deployed ML models,
> detects concept drift using multiple statistical detectors, triggers intelligent
> retraining, maintains versioned model checkpoints with rollback capability,
> and visualises the entire lifecycle in real time.

---

## Project

The complete implementation lives in the **`AutoDrift/`** directory:

```bash
cd AutoDrift
pip install -r ../requirements.txt
python rebuild_artifacts.py
streamlit run app.py
```

See [AutoDrift/README.md](AutoDrift/README.md) for full documentation.

---

## Key Features

| Feature | Description |
|---|---|
| **Multi-Detector** | OASW, ADWIN, KSWIN run in parallel |
| **Adaptive Retraining** | Triggered by any detector, with configurable cooldown |
| **Model Versioning** | JSON manifest + `.pkl` checkpoints per drift event |
| **Rollback** | Automatic rollback if retrained model underperforms |
| **Drift Severity Score** | Custom DSS metric: `0.6×frequency + 0.4×earliness` |
| **Two Domains** | CIC-IDS-2017 (network) + INSECTS (sensor streams) |
| **Live Dashboard** | 3-tab Streamlit app with domain selector |

---

## Datasets

| Dataset | Domain | Drift Type |
|---|---|---|
| **CIC-IDS-2017** | Network intrusion | Covariate (attack evolution) |
| **INSECTS** | Insect sensor streams | Abrupt, Gradual, Incremental |

---

## Academic Lineage

> *Li Yang and Abdallah Shami, "A Lightweight Concept Drift Detection and
> Adaptation Framework for IoT Data Streams," IEEE Internet of Things
> Magazine, 2021.*

---

## License

MIT
