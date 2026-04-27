"""
core.trainer
=============
Trains a baseline Random Forest classifier on the initial training split.
"""

import logging
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from typing import Tuple

logger = logging.getLogger(__name__)


class Trainer:
    """
    Handles baseline model training.

    Uses ``RandomForestClassifier`` as the default estimator, matching
    the project requirement for a simple, interpretable baseline.
    """

    @staticmethod
    def train_baseline(
        X_train: np.ndarray,
        y_train: np.ndarray,
        n_estimators: int = 100,
        random_state: int = 42,
        **kwargs,
    ) -> Tuple[RandomForestClassifier, float]:
        """
        Train a baseline Random Forest model.

        Parameters
        ----------
        X_train : ndarray of shape (n_samples, n_features)
        y_train : ndarray of shape (n_samples,)
        n_estimators : int
            Number of trees (default: 100).
        random_state : int
            Random seed for reproducibility (default: 42).

        Returns
        -------
        model : RandomForestClassifier
            The fitted model.
        train_accuracy : float
            Accuracy on the training set.
        """
        logger.info(
            "Training baseline Random Forest (%d trees) on %d samples …",
            n_estimators, len(y_train),
        )

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
            **kwargs,
        )
        model.fit(X_train, y_train)

        train_acc = float(np.mean(model.predict(X_train) == y_train))
        logger.info("Baseline training accuracy: %.4f", train_acc)

        return model, train_acc
