"""Step 4: one alarm from several detectors.

Each detector has its own score scale (squared error, deg/s, sample counts), so the
scores cannot be compared directly. Divided by its own threshold, every score means
the same thing: above 1 = that detector raises an alarm. The combined score is the
largest of these, so the combination alarms when ANY detector does.
"""
import numpy as np


def combine(scores: dict[str, np.ndarray], thresholds: dict[str, float]) -> np.ndarray:
        ratios = [scores[name] / thresholds[name] for name in scores]               # BOŞLUK 6
        return np.max(ratios, axis=0)


def which_detector(scores, thresholds) -> np.ndarray:
    """Name of the detector with the largest ratio, per window (for explaining an alarm)."""
    names = list(scores)
    ratios = np.stack([scores[n] / thresholds[n] for n in names])
    return np.array(names)[ratios.argmax(axis=0)]
