import numpy as np
import pytest

from anomaly.baseline import StatDetector, pick_threshold, window_features
from anomaly.data import make_windows
from anomaly.dataset import build_eval_set
from anomaly.inject import bias, spike, stuck, vibration


def flat_imu(n=3000, seed=0):
    """Board lying still: z = 1 g, small noise, no rotation."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, [0.005, 0.005, 0.005, 0.2, 0.2, 0.2], size=(n, 6)).astype(np.float32)
    x[:, 2] += 1.0
    return x


def test_features_shape_and_meaning():
    x = flat_imu(200)
    x[150, 3] += 100.0                          # a spike on gx
    f = window_features(make_windows(x, 100, 100))
    assert f.shape == (2, 14)
    assert f[1, 6 + 3] > 99                     # max_jump of gx in window 2
    assert f[0, 6 + 3] < 5


def test_gyro_vs_accel_sees_a_bias_while_still():
    x = flat_imu(100)
    xb, _ = bias(x, 0, 100, dps=5.0)
    f0 = window_features(x[None])[0]
    fb = window_features(xb[None])[0]
    assert abs(f0[12]) < 0.5
    assert fb[12] == pytest.approx(5.0, abs=0.5)   # 5 deg/s for 1 s = 5 deg of disagreement


def test_score_is_low_for_normal_and_high_for_faults():
    x = flat_imu()
    det = StatDetector().fit(make_windows(x[:2000], stride=10))
    test = x[2000:]
    normal = det.score(make_windows(test)).max()
    for faulty in (spike(test, 500)[0], vibration(test, 300, 150)[0],
                   stuck(test, 300, 150)[0], bias(test, 300, 150)[0]):
        assert det.score(make_windows(faulty)).max() > 2 * normal


def test_detector_uses_median_not_mean():
    w = make_windows(flat_imu(2000), stride=10)
    w[0, :, 3] += 1000.0                        # one crazy window in the training data
    det = StatDetector().fit(w)
    clean = StatDetector().fit(make_windows(flat_imu(2000), stride=10))
    assert det.median[3] == pytest.approx(clean.median[3], rel=0.2)


def test_pick_threshold():
    s = np.arange(1000, dtype=float)
    assert pick_threshold(s, 0.99) == pytest.approx(989.01)
    assert np.mean(s > pick_threshold(s)) == pytest.approx(0.01, abs=0.002)


def test_build_eval_set_labels():
    x = flat_imu(1000)
    w, y, kinds = build_eval_set(x, np.random.default_rng(0), repeats=3)
    assert len(w) == len(y) == len(kinds) == 4 * 3 * 19
    assert set(kinds) == {"normal", "spike", "vibration", "stuck", "bias"}
    assert np.all((kinds == "normal") == (y == 0))
