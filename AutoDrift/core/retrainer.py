"""
core.retrainer
===============
Sliding-window adaptive retraining logic.

Maintains a rolling buffer of recent ``(X, y)`` samples. When a drift
detector fires, the pipeline calls ``retrain()`` to fit a new model on
the buffered data, with optional checkpoint/rollback via ``Versioner``.
"""

import copy
import logging
import numpy as np
from collections import deque
from typing import Any, Deque, Optional, Tuple

logger = logging.getLogger(__name__)


class AdaptiveRetrainer:
    """
    Drift-aware retrainer wrapping any sklearn-compatible classifier.

    Parameters
    ----------
    base_estimator : sklearn-compatible estimator
        The underlying classifier. Must implement ``fit(X, y)`` and
        ``predict(X)``.
    buffer_size : int
        Maximum number of recent samples retained for retraining
        (default: 4320, matching the OASW win2 hyperparameter).
    """

    def __init__(self, base_estimator: Any, buffer_size: int = 4320) -> None:
        self.base_estimator = base_estimator
        self.buffer_size = buffer_size
        self.model = copy.deepcopy(base_estimator)
        self.X_buffer: Deque[np.ndarray] = deque(maxlen=buffer_size)
        self.y_buffer: Deque[Any] = deque(maxlen=buffer_size)

    def add_sample(self, x: np.ndarray, y: Any) -> None:
        """Add a single ``(x, y)`` instance to the retraining buffer."""
        self.X_buffer.append(x)
        self.y_buffer.append(y)

    def buffer_length(self) -> int:
        """Return the number of samples currently in the buffer."""
        return len(self.X_buffer)

    def retrain(
        self,
        versioner=None,
        drift_point: int = 0,
        detector_name: str = "unknown",
        domain: str = "unknown",
    ) -> Tuple[bool, float]:
        """
        Retrain the model on the current buffer contents.

        If a ``versioner`` is provided the current model is checkpointed
        before retraining, and rolled back if the new model is worse.

        Parameters
        ----------
        versioner : Versioner, optional
        drift_point : int
            Stream index at which drift was detected.
        detector_name : str
            Name of the triggering detector.
        domain : str
            Domain label.

        Returns
        -------
        accepted : bool
            True if the new model was accepted, False on rollback.
        new_accuracy : float
            Accuracy of the accepted model on the buffer.
        """
        if len(self.X_buffer) < 10:
            logger.warning(
                "Buffer too small for retraining (%d samples).", len(self.X_buffer)
            )
            return False, 0.0

        X_new = np.array(self.X_buffer)
        y_new = np.array(self.y_buffer)

        # --- Save current model before retraining ---
        if versioner is not None:
            old_acc = float(np.mean(self.model.predict(X_new) == y_new))
            versioner.save_version(
                self.model, old_acc, drift_point, detector_name, domain
            )

        # --- Retrain on buffer ---
        new_model = copy.deepcopy(self.base_estimator)
        new_model.fit(X_new, y_new)
        new_acc = float(np.mean(new_model.predict(X_new) == y_new))

        # --- Rollback check ---
        if versioner is not None and versioner.should_rollback(new_acc):
            logger.warning(
                "Retrained model (acc=%.4f) worse than previous. Rolling back.",
                new_acc,
            )
            rolled_back = versioner.rollback()
            if rolled_back is not None:
                self.model = rolled_back
            return False, new_acc
        else:
            self.model = new_model
            logger.info(
                "Retrained model accepted (acc=%.4f) at sample %d.",
                new_acc, drift_point,
            )
            self.X_buffer.clear()
            self.y_buffer.clear()
            return True, new_acc
