import os
import json
import joblib
import logging
from datetime import datetime
from typing import Any, List, Dict, Optional

logger = logging.getLogger(__name__)

class Versioner:
    """
    Manages model checkpoints and rollback logic.
    """
    def __init__(self, save_dir: str = "model_versions", min_improvement: float = 0.0):
        self.save_dir = save_dir
        self.min_improvement = min_improvement
        self.version_history: List[Dict] = []
        self.current_accuracy: float = 0.0
        self.current_model: Any = None
        os.makedirs(save_dir, exist_ok=True)
        self.manifest_path = os.path.join(save_dir, "versions.json")

    def save_version(self, model: Any, accuracy: float, drift_point: int, detector: str, domain: str):
        version_id = len(self.version_history) + 1
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.save_dir, f"model_v{version_id}.pkl")
        
        joblib.dump(model, filename)
        
        entry = {
            "version": version_id,
            "timestamp": ts,
            "filename": filename,
            "accuracy": round(float(accuracy), 4),
            "drift_point": drift_point,
            "detector": detector,
            "domain": domain,
            "rollback": False
        }
        self.version_history.append(entry)
        self.current_accuracy = accuracy
        self.current_model = model
        
        with open(self.manifest_path, 'w') as f:
            json.dump(self.version_history, f, indent=2)

    def should_rollback(self, new_accuracy: float) -> bool:
        return new_accuracy < (self.current_accuracy + self.min_improvement)

    def rollback(self) -> Any:
        if len(self.version_history) < 2: return self.current_model
        
        best_prev = max(self.version_history[:-1], key=lambda x: x['accuracy'])
        self.version_history[-1]['rollback'] = True
        
        # Save manifest update
        with open(self.manifest_path, 'w') as f:
            json.dump(self.version_history, f, indent=2)
            
        return joblib.load(best_prev['filename'])
