"""
core.metrics
=============
Custom metrics for evaluating drift detector and adaptive pipeline performance.

Functions
---------
drift_severity_score(drift_points, total_instances)
    Quantifies how frequently and early drift occurs (lower = more stable).

detector_comparison_table(results_by_detector)
    Builds a summary DataFrame comparing multiple detectors side-by-side.

detection_latency(detected_points, true_drift_points, tolerance)
    Measures how quickly each detected drift event follows a true drift.
"""

import numpy as np
import pandas as pd
from typing import Dict, List


def drift_severity_score(
    drift_points: List[int],
    total_instances: int,
) -> float:
    """
    Drift Severity Score (DSS).

    Combines drift frequency and earliness into a single scalar.
    Lower score = more stable model / less severe drift.

    Formula
    -------
    DSS = 0.6 × (n_drifts / total_instances)
          + 0.4 × (1 − first_drift / total_instances)

    Parameters
    ----------
    drift_points : list of int
        Stream indices at which drift was detected.
    total_instances : int
        Total number of stream samples.

    Returns
    -------
    float
        DSS in [0, 1].  Returns 0.0 if no drift was detected.
    """
    if not drift_points or total_instances == 0:
        return 0.0
    frequency = len(drift_points) / total_instances
    earliness = 1.0 - (drift_points[0] / total_instances)
    return round(0.6 * frequency + 0.4 * earliness, 6)


def detector_comparison_table(
    results_by_detector: Dict[str, Dict],
) -> pd.DataFrame:
    """
    Build a comparison DataFrame across multiple detector results.

    Parameters
    ----------
    results_by_detector : dict
        Mapping of detector_name → dict with keys:
          - 'drift_points'   : list of int
          - 'final_accuracy' : float
          - 'n_retrains'     : int  (optional)
          - 'total_instances': int

    Returns
    -------
    pd.DataFrame with columns:
        Detector | Drift Events | DSS | Final Accuracy | Retrains
    """
    rows = []
    for det_name, info in results_by_detector.items():
        dss = drift_severity_score(
            info.get("drift_points", []),
            info.get("total_instances", 1),
        )
        rows.append({
            "Detector": det_name,
            "Drift Events": len(info.get("drift_points", [])),
            "DSS": dss,
            "Final Accuracy": round(info.get("final_accuracy", 0.0), 4),
            "Retrains": info.get("n_retrains", 0),
        })

    df = pd.DataFrame(rows).set_index("Detector")
    return df.sort_values("DSS")


def detection_latency(
    detected_points: List[int],
    true_drift_points: List[int],
    tolerance: int = 500,
) -> Dict[str, float]:
    """
    Measure detection latency relative to known ground-truth drift locations.

    For each true drift point, find the nearest detected point within
    ``tolerance`` samples and record the lag.

    Parameters
    ----------
    detected_points : list of int
        Indices of detected drift events.
    true_drift_points : list of int
        Ground-truth drift indices (e.g. from the INSECTS dataset).
    tolerance : int
        Maximum allowable lag (in samples) to count as a match (default: 500).

    Returns
    -------
    dict with keys:
        'mean_latency'  : float — average lag over matched events
        'missed'        : int   — number of true drifts not detected
        'false_alarms'  : int   — detections not near any true drift
        'matched'       : int   — true drifts successfully detected
    """
    if not true_drift_points:
        return {
            "mean_latency": float("nan"),
            "missed": 0,
            "false_alarms": len(detected_points),
            "matched": 0,
        }

    latencies = []
    matched_detected = set()

    for tp in true_drift_points:
        candidates = [
            d for d in detected_points
            if tp <= d <= tp + tolerance and d not in matched_detected
        ]
        if candidates:
            best = min(candidates)
            latencies.append(best - tp)
            matched_detected.add(best)

    missed = len(true_drift_points) - len(latencies)
    false_alarms = len(detected_points) - len(matched_detected)

    return {
        "mean_latency": float(np.mean(latencies)) if latencies else float("nan"),
        "missed": missed,
        "false_alarms": max(0, false_alarms),
        "matched": len(latencies),
    }
