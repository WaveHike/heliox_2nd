"""Contract for one local, offline recognizer per worker."""
from abc import ABC, abstractmethod


class ASRAdapter(ABC):
    @abstractmethod
    def load(self, model_config):
        """Load pinned local weights, set eval mode, return actual backend and precision in a dict."""

    @abstractmethod
    def transcribe(self, waveform, sample_rate):
        """Return final ASR text from one float32 mono CPU waveform, with no cross-item state."""

    @abstractmethod
    def synchronize(self):
        """Wait for completion on the actual inference device, including remote workers if any."""

    def close(self):
        """Release worker resources."""
