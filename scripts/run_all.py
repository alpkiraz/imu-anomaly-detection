"""Compare every detector, and their combination, on the same recording, which was not used for training.

Run scripts.run_autoencoder first (it trains and saves models/autoencoder.pt).

    python -m scripts.run_all
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from anomaly.baseline import StatDetector
from anomaly.combine import combine, which_detector
from anomaly.data import load_csv
from anomaly.dataset import build_eval_set
from anomaly.io import load_detector
from anomaly.metrics import recall_at_false_alarm
from anomaly.rules import SpikeRule, StillBiasRule, StuckRule, is_saturated
from anomaly.train import reconstruction_error, window_score
from scripts.run_autoencoder import TEST_FILE, TRAIN_FILES, load_split


def eval_set(x, rng):
    """Short faults as before; a gyro bias lasts longer (10-20 s), as real bias faults do."""
    a = build_eval_set(x, rng, kinds=("spike", "vibration", "stuck"))
    b = build_eval_set(x, rng, kinds=("bias",), length_s=(10.0, 20.0))
    return tuple(np.concatenate(p) for p in zip(a, b))


def fit_detectors(model_file="models/autoencoder.pt"):
    """Everything learned from the training recordings. Returns (score, thresholds).

    score(w) gives {method: scores}, including "combined"; thresholds are the deployed
    ones of the four detectors inside the combination.
    """
    train_w, _ = load_split(TRAIN_FILES)
    model, norm, ae_threshold = load_detector(model_file)
    base = StatDetector().fit(train_w)
    spike = SpikeRule().fit(train_w)
    stuck = StuckRule()
    bias = StillBiasRule().fit(train_w)
    thresholds = {"autoencoder": ae_threshold, "spike rule": spike.threshold, "stuck rule": stuck.threshold - 0.5,
                  "bias rule": bias.threshold}

    def score(w):
        scores = {
            "baseline": base.score(w),
            "autoencoder": window_score(reconstruction_error(model, norm.transform(w))),
            "spike rule": spike.score(w),
            "stuck rule": stuck.score(w),
            "bias rule": bias.score(w),
        }
        scores["combined"] = combine({k: scores[k] for k in thresholds}, thresholds)
        return scores

    return score, thresholds


def scorable(w, y, kinds):
    """Drops windows at the sensor's range limit. Returns the rest and the dropped share."""
    sat = is_saturated(w)
    return w[~sat], y[~sat], kinds[~sat], float(sat.mean())


def main(seed=0):
    score, thresholds = fit_detectors()
    _, test = load_csv(TEST_FILE)
    w, y, kinds, dropped = scorable(*eval_set(test, np.random.default_rng(seed)))
    print(f"{dropped:.0%} of test windows hit the sensor's range limit -> reported as "
          f"'out of range', not scored")
    scores = score(w)
    parts = {k: scores[k] for k in thresholds}

    for fa in (0.01, 0.05):
        print(f"\nrecall with {fa:.0%} false alarms (same budget for every method)")
        rows = {name: recall_at_false_alarm(s, y, kinds, fa) for name, s in scores.items()}
        cols = list(next(iter(rows.values())))
        print(f"{'method':<12}" + "".join(f"{c:>10}" for c in cols))
        for name, r in rows.items():
            print(f"{name:<12}" + "".join(f"{r[c]:10.2f}" for c in cols))

    caught = (scores["combined"] > 1) & (y == 1)
    by = which_detector(parts, thresholds)[caught]
    print("\nwho raised the alarm, per fault kind (combined, deployed thresholds):")
    for kind in sorted(set(kinds) - {"normal"}):
        names, counts = np.unique(by[kinds[caught] == kind], return_counts=True)
        print(f"  {kind:<10}", ", ".join(f"{n} {c}" for n, c in zip(names, counts)) or "-")
    print(f"false alarms (combined, deployed thresholds): {(scores['combined'][y == 0] > 1).mean():.1%}")

    Path("results").mkdir(exist_ok=True)
    plt.figure(figsize=(5.5, 5))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "k:", lw=0.8)
    plt.xlabel("false alarm rate"); plt.ylabel("recall"); plt.legend(); plt.title(TEST_FILE)
    plt.savefig("results/roc.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
