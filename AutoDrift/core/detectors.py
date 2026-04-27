from abc import ABC, abstractmethod
from collections import deque
from river.drift import ADWIN, KSWIN

class BaseDriftDetector(ABC):
    """
    Unified interface for all concept drift detectors.
    """
    @abstractmethod
    def update(self, error: float) -> None:
        """Feed a binary error signal (1 = wrong, 0 = correct)."""
        pass

    @abstractmethod
    def is_warning(self) -> bool:
        """True if in pre-drift warning zone."""
        pass

    @abstractmethod
    def is_drift(self) -> bool:
        """True if drift has been confirmed."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset internal state."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifier name."""
        pass

class ADWINDetector(BaseDriftDetector):
    def __init__(self, delta: float = 0.002):
        self.delta = delta
        self._adwin = ADWIN(delta=delta)
        self._drift = False

    def update(self, error: float):
        self._drift = False
        self._adwin.update(float(error))
        if self._adwin.drift_detected:
            self._drift = True

    def is_warning(self): return False
    def is_drift(self): return self._drift
    def reset(self):
        self._adwin = ADWIN(delta=self.delta)
        self._drift = False
    @property
    def name(self): return "ADWIN"

class DDMDetector(BaseDriftDetector):
    """Uses KSWIN as a modern alternative to DDM."""
    def __init__(self, alpha: float = 0.005, window_size: int = 100):
        self.alpha = alpha
        self.window_size = window_size
        self._kswin = KSWIN(alpha=alpha, window_size=window_size)
        self._drift = False

    def update(self, error: float):
        self._drift = False
        self._kswin.update(float(error))
        if self._kswin.drift_detected:
            self._drift = True

    def is_warning(self): return False
    def is_drift(self): return self._drift
    def reset(self):
        self._kswin = KSWIN(alpha=self.alpha, window_size=self.window_size)
        self._drift = False
    @property
    def name(self): return "KSWIN (DDM)"

class OASWDetector(BaseDriftDetector):
    def __init__(self, a: float = 0.978, b: float = 0.931, win1: int = 611):
        self.a = a
        self.b = b
        self.win1 = win1
        self._window = deque(maxlen=win1)
        self._in_warning = False
        self._drift_detected = False

    def update(self, error: float):
        self._drift_detected = False
        self._window.append(float(error))
        if len(self._window) < self.win1: return
        
        window_accuracy = 1.0 - (sum(self._window) / len(self._window))
        if window_accuracy < self.b:
            self._drift_detected = True
            self._in_warning = False
        elif window_accuracy < self.a:
            self._in_warning = True
        else:
            self._in_warning = False

    def is_warning(self): return self._in_warning
    def is_drift(self): return self._drift_detected
    def reset(self):
        self._window.clear()
        self._in_warning = False
        self._drift_detected = False
    @property
    def name(self): return "OASW"
