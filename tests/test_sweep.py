import numpy as np
import pytest

from anomaly.rules import out_and_back
from anomaly.sweep import phase_step_deg, vibration_recall_by_frequency


@pytest.mark.parametrize("f, step", [(10, 36), (25, 90), (40, 144), (50, 180), (60, 144), (100, 0)])
def test_phase_step_deg(f, step):
    assert phase_step_deg(f) == pytest.approx(step)


def noisy_imu(n=3000, seed=0):
    """Gyro noise of 2 deg/s, like a board held in a hand: a slow sine also has a small
    real reversal at each peak, which must stay below the noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, [0.003, 0.003, 0.003, 2.0, 2.0, 2.0], size=(n, 6)).astype(np.float32)
    x[:, 2] += 1.0
    return x


def test_recall_by_frequency_shows_the_zigzag_blind_spot():
    fns = {"zigzag": out_and_back, "std": lambda w: w[..., 3:].std(axis=1).max(axis=1)}
    r = vibration_recall_by_frequency(noisy_imu(), fns, [5, 40], np.random.default_rng(0), repeats=5)
    assert set(r) == {"zigzag", "std"} and len(r["zigzag"]) == 2
    assert r["std"] == [1.0, 1.0]            # any 30 deg/s shake raises the std
    assert r["zigzag"][1] == 1.0             # 40 Hz: direction flips every sample
    assert r["zigzag"][0] < 0.5              # 5 Hz: smooth, no zig-zag
