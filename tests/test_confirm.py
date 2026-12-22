import json

import numpy as np

from scripts import confirm


def recording(n=13000, still=2500, rate=80.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.001, (n, 6))
    x[:, 2] += 1.0
    x[:, 3:] += rng.normal(0, 0.05, (n, 3))
    moving = np.arange(n - still) / 100
    x[still:, 3:] += rate * np.sin(2 * np.pi * 0.5 * moving)[:, None]
    return np.arange(n) / 100, x


def test_good_recording_has_no_problems():
    assert confirm.quality_problems(*recording()) == []


def test_short_recording_and_gap_are_reported():
    t, x = recording(n=6000, still=1200)
    t[3000:] += 1.0
    text = " ".join(confirm.quality_problems(t, x))
    assert "too short" in text and "gap" in text


def test_never_still_and_missing_axis_are_reported():
    t, x = recording(still=0)
    x[:, 5] = 0.1
    text = " ".join(confirm.quality_problems(t, x))
    assert "still 0%" in text and "about z" in text


def test_a_changed_file_is_noticed_but_line_endings_are_not(tmp_path, monkeypatch):
    f = tmp_path / "rules.py"
    f.write_bytes(b"a = 1\nb = 2\n")
    manifest = tmp_path / "frozen.json"
    manifest.write_text(json.dumps({str(f): confirm.file_hash(f)}))
    monkeypatch.setattr(confirm, "MANIFEST", manifest)
    f.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert confirm.changed_files() == []
    f.write_bytes(b"a = 1\nb = 3\n")
    assert confirm.changed_files() == [str(f)]
