import numpy as np
from dataclasses import dataclass, field
from typing import Generator, Iterator, Optional, Tuple

@dataclass
class StreamDataset:
    """
    Container for a prepared train/stream dataset pair.
    """
    X_train: np.ndarray
    y_train: np.ndarray
    X_stream: np.ndarray
    y_stream: np.ndarray
    domain: str = "unknown"
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y_stream)

class StreamSimulator:
    """
    Wraps a StreamDataset and yields one (x, y) pair at a time to simulate a live stream.
    """
    def __init__(self, dataset: StreamDataset, start: int = 0, end: Optional[int] = None):
        self.dataset = dataset
        self.start = start
        self.end = end if end is not None else len(dataset.X_stream)

    def __iter__(self) -> Iterator[Tuple[np.ndarray, int]]:
        for i in range(self.start, self.end):
            yield self.dataset.X_stream[i], self.dataset.y_stream[i]

    def __len__(self) -> int:
        return self.end - self.start
