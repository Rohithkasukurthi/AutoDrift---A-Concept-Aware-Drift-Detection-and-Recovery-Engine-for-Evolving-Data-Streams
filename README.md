# Adaptive Concept Drift Detection & Adaptation Framework

> A domain-agnostic framework that continuously monitors deployed ML models,
> detects concept drift using multiple statistical detectors, triggers intelligent
> retraining, maintains versioned model checkpoints with rollback capability,
> and visualises the entire lifecycle in real time.

---

## Quick Start

1. **Clone & Install**
   ```bash
   git clone https://github.com/Rohithkasukurthi/AutoDrift---A-Concept-Aware-Drift-Detection-and-Recovery-Engine-for-Evolving-Data-Streams.git
   cd AutoDrift---A-Concept-Aware-Drift-Detection-and-Recovery-Engine-for-Evolving-Data-Streams
   pip install -r requirements.txt
   ```

2. **Data Setup**
   - **INSECTS**: Automatically downloaded via `river` library.
   - **CIC-IDS-2017**: Download the dataset from [Kaggle](https://www.kaggle.com/datasets/cicdataset/cicids2017) and place the `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` file into `AutoDrift/data/cicids2017/`.

3. **Initialize & Run**
   ```bash
   cd AutoDrift
   python rebuild_artifacts.py
   streamlit run app.py
   ```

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

## Academic Lineage

> *Li Yang and Abdallah Shami, "A Lightweight Concept Drift Detection and
> Adaptation Framework for IoT Data Streams," IEEE Internet of Things
> Magazine, 2021.*

---

## License

MIT
