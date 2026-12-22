import numpy as np
import pytest

from anomaly.combine import combine, which_detector
from anomaly.metrics import recall_at_false_alarm


def test_combine_alarms_when_any_detector_does():
    scores = {"a": np.array([0.5, 3.0, 0.1]), "b": np.array([12.0, 10.0, 40.0])}
    thresholds = {"a": 1.0, "b": 20.0}
    c = combine(scores, thresholds)
    assert c == pytest.approx([0.6, 3.0, 2.0])
    assert (c > 1).tolist() == [False, True, True]
    assert which_detector(scores, thresholds).tolist() == ["b", "a", "b"]


def test_recall_at_false_alarm():
    rng = np.random.default_rng(0)
    normal = rng.normal(size=1000)
    scores = np.concatenate([normal, [5.0] * 10, [0.0] * 10])
    labels = np.array([0] * 1000 + [1] * 20)
    kinds = np.array(["normal"] * 1000 + ["spike"] * 10 + ["stuck"] * 10)
    r = recall_at_false_alarm(scores, labels, kinds, false_alarm=0.01)
    assert r == {"spike": 1.0, "stuck": 0.0, "mean": 0.5}
