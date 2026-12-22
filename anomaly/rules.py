"""Step 4: physics rules for the faults the autoencoder cannot see.

Both faults look like PLAUSIBLE signals, so a model that only asks "have I seen a
shape like this?" accepts them:

  stuck  A flat line looks like a board lying still: easy to rebuild.
         Physics: a real sensor always has noise, so it never repeats all six
         values exactly. In 48 500 real samples this never happened once.
  spike  One wrong sample is diluted 1:100 in the window's average error.
         Physics: the board has mass, so its rotation rate cannot jump away and
         straight back within one 10 ms sample.
  bias   A constant offset of a few deg/s is tiny next to real motion.
         Physics: when the board is still, the gyro must read its resting value
         (the bias measured in Projects 3 and 4). Only checkable while still:
         during motion the offset is hidden in the motion itself.
"""
import numpy as np

ACCEL = slice(0, 3)
GYRO = slice(3, 6)


def longest_identical_run(w: np.ndarray) -> np.ndarray:
    """Per window, the most consecutive samples with ALL channels exactly equal. (M,)"""
    same = np.all(w[:, 1:] == w[:, :-1], axis=2)            # (M, T-1): sample equals the previous one
    best = np.zeros(len(w), dtype=int)
    run = np.zeros(len(w), dtype=int)
    for t in range(same.shape[1]):
        run = np.where(same[:, t], run + 1,0 )              # grow the run, or start again   # BOŞLUK 1
        best = np.maximum(best, run)
    return best + (best > 0)                                # k repeats = k + 1 equal samples


class StuckRule:
    """Alarm when `min_run` or more consecutive samples are exactly equal. Needs no training."""

    def __init__(self, min_run: int = 3):
        self.threshold = min_run

    def score(self, w: np.ndarray) -> np.ndarray:
        return longest_identical_run(w).astype(float)


def out_and_back(w: np.ndarray) -> np.ndarray:
    """Per window, the largest one-sample excursion on a gyro axis: a jump that is
    immediately undone (up then down, or down then up). (M,) in deg/s."""
    d = np.diff(w[..., GYRO], axis=1)                       # (M, T-1, 3) change per sample
    into, out = d[:, :-1], d[:, 1:]                         # step into sample t, step out of it
    reverses = np.sign(into) != np.sign(out)                                    # BOŞLUK 2
    size = np.minimum(np.abs(into), np.abs(out))            # both steps must be large
    return np.where(reverses, size, 0.0).max(axis=(1, 2))


class SpikeRule:
    """Alarm when a one-sample excursion is larger than almost any seen in normal data."""

    def fit(self, normal_windows: np.ndarray, quantile: float = 0.99) -> "SpikeRule":
        self.threshold = float(np.quantile(out_and_back(normal_windows), quantile))
        return self

    def score(self, w: np.ndarray) -> np.ndarray:
        return out_and_back(w)


def is_still(w: np.ndarray, accel_std_g: float = 0.01, gyro_std_dps: float = 0.5,
             g_tol: float = 0.05) -> np.ndarray:
    """Board at rest: accelerometer measuring only gravity (|a| close to 1 g), and
    neither sensor wobbling.

    The gyro is judged by its std, not its mean: a constant bias moves the mean but
    leaves the std unchanged, so a bias fault cannot hide itself by changing this
    decision. The std check is needed because turning the board flat on the table
    (yaw) leaves the accelerometer unchanged.
    """
    steady = ((w[..., ACCEL].std(axis=1).max(axis=1) < accel_std_g)
              & (w[..., GYRO].std(axis=1).max(axis=1) < gyro_std_dps))
    magnitude = np.linalg.norm(w[..., ACCEL], axis=2)                          # (M, T)
    only_gravity = np.abs(magnitude - 1.0).max(axis=1) < g_tol                # BOŞLUK 3
    return steady & only_gravity


class StillBiasRule:
    """While still, how far is the mean gyro from its resting value? 0 while moving."""

    def fit(self, normal_windows: np.ndarray, quantile: float = 0.99) -> "StillBiasRule":
        still = normal_windows[is_still(normal_windows)]
        self.rest = np.median(still[..., GYRO].mean(axis=1), axis=0)   # (3,) deg/s at rest
        self.threshold = float(np.quantile(self.score(still), quantile))
        return self

    def score(self, w: np.ndarray) -> np.ndarray:
        deviation = np.abs(w[..., GYRO].mean(axis=1) - self.rest).max(axis=1)  # (M,)  # BOŞLUK 4
        return np.where(is_still(w), deviation, 0.0)


def is_saturated(w: np.ndarray, gyro_limit_dps: float = 250.0, accel_limit_g: float = 2.0,
                 min_samples: int = 3, margin: float = 0.999) -> np.ndarray:
    """The sensor sat at the end of its range (MPU6500 default: +-250 deg/s, +-2 g)
    for at least `min_samples` samples on some axis.

    Inside such a window the true motion is unknown (the sensor wrote its maximum
    instead), so the window is reported as "out of range" and not judged as normal
    or anomalous. A single sample at the limit is not enough: that is what a spike
    looks like, and spikes must still be scored.
    """
    limit = np.array([accel_limit_g] * 3 + [gyro_limit_dps] * 3)
    at_limit = np.abs(w) >= margin * limit                  # (M, T, 6)
    return (at_limit.sum(axis=1) >= min_samples).any(axis=1)                    # BOŞLUK 5
