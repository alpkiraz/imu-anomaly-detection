from pathlib import Path

import numpy as np
import pytest

from anomaly.data import (CHANNELS, Normalizer, load_csv, make_windows, split_at_gaps,
                          windows_from_files)

REAL = Path(__file__).resolve().parent.parent / "data" / "real_session_01.csv"


def write_csv(path, t, x):
    with open(path, "w") as f:
        f.write("t_s," + ",".join(CHANNELS) + ",roll_deg,pitch_deg\n")
        for ti, row in zip(t, x):
            f.write(f"{ti}," + ",".join(str(v) for v in row) + ",0,0\n")


def test_load_csv_reads_the_six_sensor_channels(tmp_path):
    t = np.arange(5) / 100
    x = np.arange(30, dtype=np.float32).reshape(5, 6)
    write_csv(tmp_path / "a.csv", t, x)
    t2, x2 = load_csv(tmp_path / "a.csv")
    assert np.allclose(t2, t) and np.allclose(x2, x)
    assert x2.dtype == np.float32 and x2.shape == (5, 6)


def test_split_at_gaps_cuts_at_resets_and_long_gaps():
    t = np.array([0.00, 0.01, 0.02, 5.00, 5.01, 0.00, 0.01])   # long gap, then time goes back
    x = np.arange(7 * 6, dtype=np.float32).reshape(7, 6)
    pieces = split_at_gaps(t, x)
    assert [len(p) for p in pieces] == [3, 2, 2]
    assert np.array_equal(np.concatenate(pieces), x)


def test_make_windows_shape_and_overlap():
    x = np.arange(1000 * 6, dtype=np.float32).reshape(1000, 6)
    w = make_windows(x, size=100, stride=50)
    assert w.shape == (19, 100, 6)              # starts 0, 50, ..., 900
    assert np.array_equal(w[1, 0], x[50])
    assert np.array_equal(w[-1, -1], x[999])


def test_make_windows_too_short_is_empty():
    assert make_windows(np.zeros((50, 6), np.float32)).shape == (0, 100, 6)


def test_normalizer_gives_mean_0_std_1_per_channel():
    rng = np.random.default_rng(0)
    w = (rng.normal(size=(200, 100, 6)) * [1, 2, 3, 10, 20, 30] + [0, 0, 1, -1.6, 1.1, 0.1]).astype(np.float32)
    n = Normalizer().fit(w)
    z = n.transform(w)
    assert np.allclose(z.mean(axis=(0, 1)), 0, atol=1e-4)
    assert np.allclose(z.std(axis=(0, 1)), 1, atol=1e-3)
    assert n.mean.shape == (6,)


@pytest.mark.skipif(not REAL.exists(), reason="sample recording missing")
def test_real_recording_from_the_ground_station():
    t, x = load_csv(REAL)
    assert len(x) == 5131
    assert x[:300, 2].mean() == pytest.approx(1.0, abs=0.05)     # lying flat for the first 3 s: z ≈ +1 g
    w = windows_from_files([REAL])
    assert w.shape == (101, 100, 6)
