"""
AutoDrift core package
======================
Re-exports all public classes for convenient imports.
"""

from core.preprocessor import Preprocessor, CICPreprocessor, InsectsPreprocessor, load_dataset
from core.trainer import Trainer
from core.stream import StreamDataset, StreamSimulator
from core.detectors import BaseDriftDetector, ADWINDetector, DDMDetector, OASWDetector
from core.retrainer import AdaptiveRetrainer
from core.versioner import Versioner
from core.metrics import drift_severity_score, detector_comparison_table, detection_latency

__all__ = [
    "Preprocessor", "CICPreprocessor", "InsectsPreprocessor", "load_dataset",
    "Trainer",
    "StreamDataset", "StreamSimulator",
    "BaseDriftDetector", "ADWINDetector", "DDMDetector", "OASWDetector",
    "AdaptiveRetrainer",
    "Versioner",
    "drift_severity_score", "detector_comparison_table", "detection_latency",
]
