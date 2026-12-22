"""Step 2: anomaly detection without a neural network.

Every window is reduced to a few numbers (features) that a fault should change:

  std        per channel. Vibration makes it larger; a stuck sensor makes it 0.
  max_jump   largest change between two samples, per channel. Spikes make it huge.
  gyro_vs_accel  roll/pitch change measured two ways over the window:
             integrated gyro vs. accelerometer angles (as in Project 1).
             A gyro bias makes the two disagree.

The detector learns what these numbers look like in NORMAL data (median and
spread), then scores a window by how far its most unusual feature is from normal.
"""
import numpy as np

from anomaly.data import RATE_HZ


def window_features(w: np.ndarray) -> np.ndarray:
    """w: (M, T, 6) in physical units (g, deg/s). Returns (M, 14)."""
    std = w.std(axis=1)                                         # (M, 6)
    max_jump = np.abs(np.diff(w, axis=1)).max(axis=1)           # (M, 6)  # BOŞLUK 2

    ax, ay, az = w[..., 0], w[..., 1], w[..., 2]
    roll = np.degrees(np.arctan2(ay, az))
    pitch = np.degrees(np.arctan2(-ax, np.hypot(ay, az)))
    # Angle change according to the accelerometer: last sample minus first.
    d_roll = roll[:, -1] - roll[:, 0]
    d_pitch = pitch[:, -1] - pitch[:, 0]
    # Angle change according to the gyro: rate * dt, summed.
    i_roll = w[..., 3].sum(axis=1) * (1 / RATE_HZ)                                   # BOŞLUK 3
    i_pitch = w[..., 4].sum(axis=1) / RATE_HZ
    gyro_vs_accel = np.stack([i_roll - d_roll, i_pitch - d_pitch], axis=1)    # (M, 2)

    return np.concatenate([std, max_jump, gyro_vs_accel], axis=1)


class StatDetector:
    """Robust z-score: (feature - median) / MAD, using normal data only.

    Median and MAD are used instead of mean and std because a few odd windows
    in the training data would pull a mean/std a lot, but barely move a median.
    """

    def fit(self, normal_windows: np.ndarray) -> "StatDetector":
        f = window_features(normal_windows)
        self.median = np.median(f, axis=0)                                     # BOŞLUK 4
        # 1.4826 * MAD equals the std for normally distributed data.
        self.spread = 1.4826 * np.median(np.abs(f - self.median), axis=0) + 1e-6
        return self

    def score(self, windows: np.ndarray) -> np.ndarray:
        """One number per window: how many 'spreads' the most unusual feature is away."""
        z = (window_features(windows) - self.median) / self.spread
        return np.abs(z).max(axis=1)
                                           # BOŞLUK 5


def pick_threshold(normal_scores: np.ndarray, quantile: float = 0.99) -> float:
    """Score above which a window is called anomalous.

    Chosen so that only (1 - quantile) of normal windows are flagged: a 1 %
    false-alarm budget, decided without looking at any anomalies.
    """
    return float(np.quantile(normal_scores, quantile))                        # BOŞLUK 6
