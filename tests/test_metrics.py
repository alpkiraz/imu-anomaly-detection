import numpy as np
import pytest

from anomaly.metrics import confusion, precision_recall_f1, report


def test_confusion():
    labels = [1, 1, 1, 0, 0, 0, 0]
    pred = [1, 1, 0, 1, 0, 0, 0]
    assert confusion(labels, pred) == (2, 1, 1, 3)


def test_precision_recall_f1():
    p, r, f1 = precision_recall_f1([1, 1, 1, 1, 0, 0], [1, 0, 0, 0, 1, 0])
    assert p == pytest.approx(0.5)     # 2 alarms, 1 real
    assert r == pytest.approx(0.25)    # 4 faults, 1 caught
    assert f1 == pytest.approx(2 * 0.5 * 0.25 / 0.75)


def test_no_alarms_does_not_divide_by_zero():
    assert precision_recall_f1([1, 0], [0, 0]) == (0.0, 0.0, 0.0)


def test_report_per_kind():
    scores = np.array([0.1, 0.2, 0.3, 5.0, 6.0, 0.25])
    labels = np.array([0, 0, 0, 1, 1, 1])
    kinds = np.array(["normal"] * 3 + ["spike", "spike", "stuck"])
    rows = report(scores, labels, kinds, threshold=1.0)
    assert rows["spike"] == {"recall": 1.0, "auc": 1.0}
    assert rows["stuck"]["recall"] == 0.0
    assert rows["stuck"]["auc"] == pytest.approx(2 / 3)
    assert rows["all"]["precision"] == 1.0
    assert rows["all"]["false_alarm_rate"] == 0.0
