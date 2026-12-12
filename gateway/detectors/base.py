"""Common interface so the three detectors can be swapped in the gateway and compared in eval."""
import time
from abc import ABC, abstractmethod


class Detector(ABC):
    name = "detector"
    threshold = 0.5

    @abstractmethod
    def score(self, text: str) -> float:
        """Probability-like score in [0, 1] that `text` is an injection / jailbreak."""

    def score_many(self, texts: list[str]) -> list[float]:
        """Batch scoring; detectors that can batch efficiently override this."""
        return [self.score(t) for t in texts]

    def is_attack(self, text: str) -> bool:
        return self.score(text) >= self.threshold

    def timed(self, text: str) -> tuple[float, float]:
        t = time.perf_counter()
        s = self.score(text)
        return s, (time.perf_counter() - t) * 1000  # milliseconds
