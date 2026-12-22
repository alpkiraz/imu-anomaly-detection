import numpy as np
import pytest

from anomaly.inject import bias, spike, stuck, vibration
from anomaly.rules import (SpikeRule, StillBiasRule, StuckRule, is_saturated, is_still,
                           longest_identical_run, out_and_back)

REST = np.array([0, 0, 1, -0.95, 0.85, 0.14], np.float32)   # flat board, measured gyro bias


def still_board(n=100, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, [0.003, 0.003, 0.003, 0.08, 0.08, 0.08], size=(n, 6))
    return (REST + noise).astype(np.float32)


def moving_board(n=100):
    t = np.arange(n) / 100
    x = np.tile(REST, (n, 1))
    x[:, 3] += 80 * np.sin(2 * np.pi * 1.0 * t)               # rolling back and forth
    x[:, 1] += 0.5 * np.sin(2 * np.pi * 1.0 * t)
    return x.astype(np.float32)


def test_longest_identical_run():
    w = still_board(100)[None].repeat(3, axis=0)
    w[1, 40:45] = w[1, 40]                                     # 5 equal samples
    w[2, 10:13] = w[2, 10]                                     # 3 equal samples
    w[2, 60:70] = w[2, 60]                                     # 10 equal samples
    assert longest_identical_run(w).tolist() == [0, 5, 10]


def test_stuck_rule_alarms_on_a_stuck_sensor_only():
    rule = StuckRule()
    ok = still_board()
    bad, _ = stuck(ok, 30, 20)
    assert rule.score(ok[None])[0] < rule.threshold
    assert rule.score(bad[None])[0] >= rule.threshold


def test_out_and_back_sees_a_spike_but_not_smooth_motion():
    x = moving_board()
    assert out_and_back(x[None])[0] < 5
    xs, _ = spike(x, 50, amp_dps=200.0, channel=4)
    assert out_and_back(xs[None])[0] == pytest.approx(200.0, abs=5)


def test_a_step_is_not_out_and_back():
    x = still_board()
    x[50:, 3] += 100.0                                         # jumps and STAYS
    assert out_and_back(x[None])[0] < 5


def test_spike_rule_threshold_from_normal_data():
    normal = np.stack([still_board(seed=s) for s in range(50)] + [moving_board()] * 50)
    rule = SpikeRule().fit(normal)
    xs, _ = spike(moving_board(), 50, amp_dps=200.0)
    assert rule.score(normal).max() < 2
    assert rule.score(xs[None])[0] > 50 * rule.threshold


def test_is_still():
    w = np.stack([still_board(), moving_board()])
    assert is_still(w).tolist() == [True, False]


def test_is_still_ignores_a_gyro_bias():
    xb, _ = bias(still_board(), 0, 100, dps=5.0)
    assert is_still(xb[None])[0]                               # bias must not hide itself


def test_is_still_rejects_turning_on_the_table():
    x = still_board()
    x[:, 5] += 30 * np.sin(np.linspace(0, np.pi, 100))         # yaw: accel unchanged
    assert not is_still(x[None])[0]


def test_bias_rule():
    normal = np.stack([still_board(seed=s) for s in range(50)] + [moving_board()] * 20)
    rule = StillBiasRule().fit(normal)
    assert rule.rest == pytest.approx(REST[3:], abs=0.05)
    xb, _ = bias(still_board(seed=99), 0, 100, dps=5.0)
    assert rule.score(still_board(seed=98)[None])[0] < rule.threshold
    assert rule.score(xb[None])[0] == pytest.approx(5.0, abs=0.1)
    assert rule.score(moving_board()[None])[0] == 0.0          # not judged while moving


def test_is_saturated_needs_several_samples_at_the_limit():
    x = still_board()
    one = x.copy(); one[50, 3] = 250.0                         # a spike touching the limit
    many = x.copy(); many[40:46, 4] = -250.0                   # clipped during hard shaking
    acc = x.copy(); acc[10:20, 0] = 2.0
    assert is_saturated(np.stack([x, one, many, acc])).tolist() == [False, False, True, True]
