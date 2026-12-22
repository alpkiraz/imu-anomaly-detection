"""Train the statistical detector on the first part of a recording, test on the rest.

    python -m scripts.run_baseline data/real_session_01.csv
"""
import sys

import numpy as np

from anomaly.baseline import StatDetector, pick_threshold
from anomaly.data import load_csv, make_windows
from anomaly.dataset import build_eval_set
from anomaly.metrics import print_report, report


def main(path, train_frac=0.6, seed=0):
    _, x = load_csv(path)
    cut = int(len(x) * train_frac)
    train, test = x[:cut], x[cut:]          # split in time: the test part is never seen

    train_w = make_windows(train, stride=10)
    det = StatDetector().fit(train_w)
    threshold = pick_threshold(det.score(train_w))

    w, y, kinds = build_eval_set(test, np.random.default_rng(seed))
    print(f"train {len(train_w)} windows, test {len(w)} windows "
          f"({y.sum()} anomalous), threshold {threshold:.1f}")
    print_report("statistical baseline", report(det.score(w), y, kinds, threshold))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/real_session_01.csv")
