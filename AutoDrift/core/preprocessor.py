"""
core.preprocessor
=================
Dataset loading, cleaning, encoding, and normalisation.

Handles:
  - Missing values (drop rows with NaN / Inf)
  - Categorical column auto-detection and LabelEncoding
  - Numerical column StandardScaler normalisation
  - Factory function ``load_dataset()`` returns a ready StreamDataset
"""

import logging
import os
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Any, Dict
from sklearn.preprocessing import StandardScaler, LabelEncoder

from core.stream import StreamDataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base Preprocessor
# ---------------------------------------------------------------------------

class Preprocessor:
    """
    Base preprocessor with common cleaning and scaling logic.

    Parameters
    ----------
    scale : bool
        Whether to apply StandardScaler to numeric features (default: True).
    """

    def __init__(self, scale: bool = True):
        self.scale = scale
        self.scaler: Optional[StandardScaler] = StandardScaler() if scale else None
        self._label_encoders: Dict[str, LabelEncoder] = {}

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace infinities with NaN and drop all NaN rows."""
        df = df.copy()
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        before = len(df)
        df.dropna(inplace=True)
        dropped = before - len(df)
        if dropped:
            logger.info("Dropped %d rows with NaN/Inf values.", dropped)
        return df

    def encode_categoricals(self, df: pd.DataFrame, exclude: List[str] = None) -> pd.DataFrame:
        """
        Auto-detect categorical (object/category) columns and LabelEncode them.

        Parameters
        ----------
        df : pd.DataFrame
        exclude : list of str, optional
            Column names to skip during encoding.

        Returns
        -------
        pd.DataFrame with categorical columns replaced by integer codes.
        """
        exclude = exclude or []
        df = df.copy()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        cat_cols = [c for c in cat_cols if c not in exclude]

        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self._label_encoders[col] = le
            logger.debug("Encoded column '%s' (%d classes).", col, len(le.classes_))

        return df


# ---------------------------------------------------------------------------
# CIC-IDS-2017 Preprocessor
# ---------------------------------------------------------------------------

_CIC_VARIANT_FILES = {
    "DDoS":         "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "PortScan":     "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "WebAttacks":   "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Infiltration": "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Botnet":       "Wednesday-workingHours.pcap_ISCX.csv",
    "Monday":       "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday":      "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Friday-Morning": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
}


class CICPreprocessor(Preprocessor):
    """
    Preprocessor for CIC-IDS-2017 network intrusion dataset.

    Steps:
      1. Strip whitespace from column names
      2. Clean infinities / NaN
      3. Binarise labels: BENIGN → 0, everything else → 1
      4. Select numeric features (auto-drops Label)
      5. Optionally StandardScale
    """

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess a raw CIC-IDS-2017 DataFrame.

        Returns
        -------
        X : ndarray of shape (n_samples, n_features)
        y : ndarray of shape (n_samples,)  — binary (0 = normal, 1 = attack)
        """
        df.columns = df.columns.str.strip()
        df = self.clean_data(df)

        # Binarise labels
        y = (df["Label"] != "BENIGN").astype(int).values

        # Select numeric features only
        X_df = df.select_dtypes(include=[np.number])
        if "Label" in X_df.columns:
            X_df = X_df.drop(columns=["Label"])

        if self.scale and self.scaler is not None:
            X = self.scaler.fit_transform(X_df.values.astype(np.float32))
        else:
            X = X_df.values.astype(np.float32)

        logger.info(
            "CICPreprocessor: %d samples, %d features, %.1f%% attacks.",
            len(y), X.shape[1], 100 * y.mean(),
        )
        return X, y


# ---------------------------------------------------------------------------
# INSECTS Preprocessor
# ---------------------------------------------------------------------------

class InsectsPreprocessor(Preprocessor):
    """
    Preprocessor for the INSECTS concept drift benchmark (via river.datasets).

    Materialises the river stream into numpy arrays with train/stream split.

    Parameters
    ----------
    variant : str
        One of: 'abrupt_balanced', 'abrupt_imbalanced',
        'gradual_balanced', 'gradual_imbalanced',
        'incremental_abrupt_balanced', 'incremental_balanced',
        'incremental_reoccurring_balanced'.
    train_fraction : float
        Fraction of data used for initial training (default: 0.3).
    scale : bool
        Apply StandardScaler (default: True).
    """

    def __init__(
        self,
        variant: str = "abrupt_balanced",
        train_fraction: float = 0.3,
        scale: bool = True,
    ):
        super().__init__(scale=scale)
        self.variant = variant
        self.train_fraction = train_fraction
        self.label_encoder = LabelEncoder()

    def load_and_preprocess(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Materialise the INSECTS stream and split into train / stream sets.

        Returns
        -------
        X_train, y_train, X_stream, y_stream
        """
        from river import datasets as river_datasets

        logger.info("Loading INSECTS dataset (variant=%s) …", self.variant)
        dataset = river_datasets.Insects(variant=self.variant)

        X_list, y_list = [], []
        for x_dict, y in dataset:
            X_list.append(list(x_dict.values()))
            y_list.append(y)

        X = np.array(X_list, dtype=np.float32)
        y = self.label_encoder.fit_transform(y_list)

        split = int(len(X) * self.train_fraction)
        X_train, y_train = X[:split], y[:split]
        X_stream, y_stream = X[split:], y[split:]

        if self.scale and self.scaler is not None:
            X_train = self.scaler.fit_transform(X_train)
            X_stream = self.scaler.transform(X_stream)

        logger.info(
            "INSECTS loaded: %d train, %d stream, %d classes.",
            len(y_train), len(y_stream), len(self.label_encoder.classes_),
        )
        return X_train, y_train, X_stream, y_stream


# ---------------------------------------------------------------------------
# Factory loader
# ---------------------------------------------------------------------------

def _find_file(*candidates: str) -> Optional[str]:
    """Return the first path that exists, or None."""
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def load_dataset(
    name: str,
    data_dir: Optional[str] = None,
    variant: str = "DDoS",
    train_fraction: float = 0.2,
    scale: bool = True,
    max_rows: Optional[int] = None,
) -> StreamDataset:
    """
    Factory function that loads and preprocesses a supported dataset.

    Parameters
    ----------
    name : str
        Dataset name — 'cic-ids-2017' or 'insects'.
    data_dir : str, optional
        Directory containing raw CSV files (CIC only).
    variant : str
        CIC variant (e.g. 'DDoS') or INSECTS variant (e.g. 'abrupt_balanced').
    train_fraction : float
        Fraction of data for initial training.
    scale : bool
        Whether to StandardScale features.
    max_rows : int, optional
        Limit number of rows loaded (CIC only, for dev/testing).

    Returns
    -------
    StreamDataset
        Ready for use with StreamSimulator and the dashboard.
    """
    name_lower = name.lower().replace(" ", "").replace("_", "")

    # ── CIC-IDS-2017 ──────────────────────────────────────────────────────
    if "cic" in name_lower or "ids" in name_lower or "network" in name_lower:
        if data_dir is None:
            data_dir = _find_file(
                "data/cicids2017",
                "data/CIC-IDS-2017",
                "../data/CIC-IDS-2017",
                "../data/cicids2017",
            )
        if data_dir is None:
            raise FileNotFoundError(
                "CIC-IDS-2017 data directory not found. "
                "Place CSV files in data/cicids2017/ or specify data_dir."
            )

        if variant not in _CIC_VARIANT_FILES:
            raise ValueError(
                f"Unknown CIC variant '{variant}'. "
                f"Choose from: {list(_CIC_VARIANT_FILES.keys())}"
            )

        csv_path = os.path.join(data_dir, _CIC_VARIANT_FILES[variant])
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CIC CSV not found: {csv_path}")

        logger.info("Loading CIC-IDS-2017 (%s) from %s …", variant, csv_path)
        df = pd.read_csv(csv_path, nrows=max_rows, low_memory=False)

        prep = CICPreprocessor(scale=scale)
        X, y = prep.fit_transform(df)

        split = max(1, int(len(X) * train_fraction))
        return StreamDataset(
            X_train=X[:split],
            y_train=y[:split],
            X_stream=X[split:],
            y_stream=y[split:],
            domain="CIC-IDS-2017",
            meta={"variant": variant, "n_features": X.shape[1]},
        )

    # ── INSECTS ────────────────────────────────────────────────────────────
    elif "insect" in name_lower or "sensor" in name_lower:
        prep = InsectsPreprocessor(
            variant=variant if variant != "DDoS" else "abrupt_balanced",
            train_fraction=train_fraction,
            scale=scale,
        )
        X_train, y_train, X_stream, y_stream = prep.load_and_preprocess()

        return StreamDataset(
            X_train=X_train,
            y_train=y_train,
            X_stream=X_stream,
            y_stream=y_stream,
            domain="INSECTS",
            meta={
                "variant": prep.variant,
                "classes": list(prep.label_encoder.classes_),
                "n_features": X_train.shape[1],
            },
        )

    else:
        raise ValueError(
            f"Unknown dataset '{name}'. Supported: 'cic-ids-2017', 'insects'."
        )
