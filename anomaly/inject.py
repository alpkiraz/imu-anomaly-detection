"""Step 1: put known faults into clean IMU data, so detection can be measured.

Each function returns a NEW array (the input is not changed) and a per-sample
label array: 1 where the fault is, 0 elsewhere. The faults are the ones a real
IMU on a vehicle can show:

  spike      one sample jumps (electrical glitch, bad read)
  vibration  a 40 Hz shake on top of the motion (loose mount, damaged propeller)
  stuck      the sensor keeps repeating its last value (frozen driver or bus)
  bias       the gyro suddenly reads a few deg/s too much (sensor fault)
"""
import numpy as np

from anomaly.data import RATE_HZ

ACCEL = slice(0, 3)
GYRO = slice(3, 6)
KINDS = ("spike", "vibration", "stuck", "bias")


def _labels(n: int, start: int, end: int) -> np.ndarray:
    y = np.zeros(n, dtype=np.int8)
    y[start:end] = 1
    return y


def spike(x, start, amp_dps=300.0, channel=3):
    x = x.copy()
    x[start, channel] += amp_dps
    return x, _labels(len(x), start, start + 1)


def vibration(x, start, length, accel_g=0.3, gyro_dps=30.0, freq_hz=40.0):
    x = x.copy()
    t = np.arange(length) / RATE_HZ
    wave = np.sin(2 * np.pi * freq_hz * t)[:, None]       # shape (length, 1): same wave on every axis
    x[start:start + length, ACCEL] += accel_g * wave                          # BOŞLUK 6
    x[start:start + length, GYRO] += gyro_dps * wave
    return x, _labels(len(x), start, start + length)


def stuck(x, start, length):
    x = x.copy()
    x[start:start + length] = x[start]        # every sample repeats the first one  # BOŞLUK 7
    return x, _labels(len(x), start, start + length)


def bias(x, start, length, dps=5.0):
    x = x.copy()
    x[start:start + length, GYRO] += dps                                       # BOŞLUK 8
    return x, _labels(len(x), start, start + length)


def inject_random(x, kind, rng, length_s=(1.0, 3.0)):
    """One fault of the given kind at a random place."""
    length = int(rng.uniform(*length_s) * RATE_HZ)
    start = int(rng.integers(0, len(x) - length))
    if kind == "spike":
        return spike(x, start, channel=int(rng.integers(3, 6)))
    if kind == "vibration":
        return vibration(x, start, length)
    if kind == "stuck":
        return stuck(x, start, length)
    if kind == "bias":
        return bias(x, start, length)
    raise ValueError(kind)


def window_labels(y: np.ndarray, size: int, stride: int) -> np.ndarray:
    """A window is anomalous if any sample in it is."""
    starts = range(0, len(y) - size + 1, stride)
    return np.array([int(y[s:s + size].any()) for s in starts], dtype=np.int8)
