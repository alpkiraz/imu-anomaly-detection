"""Step 1: load IMU recordings and cut them into fixed-size windows.

The CSV files come from the ground station (Project 4):
    t_s, ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps, roll_deg, pitch_deg

The model looks at the raw sensor channels only (accel + gyro, 6 channels),
one window of WINDOW samples at a time.
"""
import csv
from pathlib import Path

import numpy as np

CHANNELS = ["ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]
RATE_HZ = 100
WINDOW = 100          # 1 s of data per window
STRIDE = 50           # windows overlap by half
MAX_GAP_S = 0.05      # a longer gap between samples (e.g. a board reset) splits the recording


def load_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns (t, x): times in s, shape (N,), and the 6 sensor channels, shape (N, 6)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t_s"]) for r in rows])
    x = np.array([[float(r[c]) for c in CHANNELS] for r in rows], dtype=np.float32)
    return t, x


def split_at_gaps(t: np.ndarray, x: np.ndarray, max_gap_s: float = MAX_GAP_S) -> list[np.ndarray]:
    """Pieces of x with no time gap inside, so that no window spans a reset."""
    dt = np.diff(t)
    # Indices where the next sample is too far away (or time went backwards).
    cuts = np.where((dt > max_gap_s) | (dt <= 0))[0] + 1                      # BOŞLUK 1
    return [piece for piece in np.split(x, cuts) if len(piece) > 0]


def make_windows(x: np.ndarray, size: int = WINDOW, stride: int = STRIDE) -> np.ndarray:
    """Cut x (N, C) into overlapping windows, shape (M, size, C)."""
    if len(x) < size:
        return np.empty((0, size, x.shape[1]), dtype=x.dtype)
    starts = range(0, len(x) - size + 1, stride)                               # BOŞLUK 2
    return  np.stack([x[s:s + size] for s in starts])                         # BOŞLUK 3


def windows_from_files(paths: list[str | Path], size: int = WINDOW,
                       stride: int = STRIDE) -> np.ndarray:
    parts = []
    for p in paths:
        t, x = load_csv(p)
        for piece in split_at_gaps(t, x):
            w = make_windows(piece, size, stride)
            if len(w):
                parts.append(w)
    return np.concatenate(parts) if parts else np.empty((0, size, len(CHANNELS)), np.float32)


class Normalizer:
    """Scales every channel to mean 0, std 1, using statistics of the training data only."""

    def fit(self, windows: np.ndarray) -> "Normalizer":
        # One mean and one std per channel, over all windows and all time steps.
        self.mean = windows.mean(axis=(0,1))                                  # BOŞLUK 4
        self.std = windows.std(axis=(0, 1)) + 1e-6   # + a tiny number: never divide by 0
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        return ((windows - self.mean) / self.std).astype(np.float32)          # BOŞLUK 5


def split_blocks(x: np.ndarray, block: int = 1000, val_every: int = 5,
                 val_offset: int = 2) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split a recording into blocks of `block` samples (10 s); every `val_every`-th block
    goes to validation, the rest to training.

    Why blocks and not random windows? Windows overlap: with stride 10 a window shares
    90 % of its samples with its neighbour. Random windows in validation would then be
    almost copies of training windows, and the validation error would look too good.
    Why not just the last 20 %? Recordings end with the board lying still, so the
    validation set would be the easiest part.
    """
    train, val = [], []
    for j, start in enumerate(range(0, len(x), block)):
        piece = x[start:start + block]
        if j % val_every == val_offset:                                        # BOŞLUK 1
            val.append(piece)
        else:
            train.append(piece)
    return train, val
