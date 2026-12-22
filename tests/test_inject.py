import numpy as np
import pytest

from anomaly.inject import (KINDS, bias, inject_random, spike, stuck, vibration, window_labels)


@pytest.fixture
def clean():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, size=(1000, 6)).astype(np.float32)
    x[:, 2] += 1.0
    return x


def test_input_is_never_changed(clean):
    before = clean.copy()
    for f in (lambda x: spike(x, 10), lambda x: vibration(x, 10, 100),
              lambda x: stuck(x, 10, 100), lambda x: bias(x, 10, 100)):
        f(clean)
    assert np.array_equal(clean, before)


def test_spike_changes_one_sample(clean):
    x, y = spike(clean, 500, amp_dps=300.0, channel=4)
    assert x[500, 4] - clean[500, 4] == pytest.approx(300.0)
    assert np.count_nonzero(x != clean) == 1
    assert y.sum() == 1 and y[500] == 1


def test_vibration_is_a_40_hz_wave_on_all_axes(clean):
    x, y = vibration(clean, 200, 100, accel_g=0.3, gyro_dps=30.0)
    d = x - clean
    # Sampled at 100 Hz, a 40 Hz sine never lands exactly on its peak: 0.95 of it.
    assert 0.27 < np.abs(d[200:300, 0]).max() <= 0.3 + 1e-6
    assert 27 < np.abs(d[200:300, 5]).max() <= 30 + 1e-4
    spectrum = np.abs(np.fft.rfft(d[200:300, 3]))
    assert np.argmax(spectrum) == 40            # 100 samples at 100 Hz: bin k = k Hz
    assert np.all(d[:200] == 0) and np.all(d[300:] == 0)
    assert y[200:300].all() and y.sum() == 100


def test_stuck_repeats_the_first_value(clean):
    x, y = stuck(clean, 300, 150)
    assert np.all(x[300:450] == clean[300])
    assert np.array_equal(x[450:], clean[450:])
    assert y.sum() == 150


def test_bias_shifts_only_the_gyro(clean):
    x, y = bias(clean, 100, 200, dps=5.0)
    d = x - clean
    assert np.allclose(d[100:300, 3:], 5.0)
    assert np.all(d[:, :3] == 0)
    assert np.all(d[:100] == 0) and np.all(d[300:] == 0)


@pytest.mark.parametrize("kind", KINDS)
def test_inject_random_labels_where_it_changed(clean, kind):
    x, y = inject_random(clean, kind, np.random.default_rng(3))
    changed = np.any(x != clean, axis=1)
    assert y.any()
    assert not np.any(changed & (y == 0))       # nothing changed outside the label


def test_window_labels():
    y = np.zeros(300, np.int8)
    y[120] = 1
    assert window_labels(y, 100, 50).tolist() == [0, 1, 1, 0, 0]
