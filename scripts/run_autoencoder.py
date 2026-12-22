"""Train the autoencoder on normal recordings, test it on a recording it has never seen,
and compare it with the statistical baseline on exactly the same test set.

    python -m scripts.run_autoencoder
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                   # draw to a file, no window
import matplotlib.pyplot as plt
import numpy as np

from anomaly.baseline import StatDetector, pick_threshold
from anomaly.data import Normalizer, load_csv, make_windows, split_blocks
from anomaly.dataset import build_eval_set
from anomaly.io import save_detector
from anomaly.metrics import print_report, report
from anomaly.train import reconstruction_error, train_autoencoder, window_score

TRAIN_FILES = ["data/real_session_01.csv", "data/normal_02.csv", "data/normal_03.csv"]
TEST_FILE = "data/normal_04.csv"
LATENT = 16


def load_split(files):
    train, val = [], []
    for f in files:
        _, x = load_csv(f)
        t_pieces, v_pieces = split_blocks(x)
        train += [make_windows(p, stride=10) for p in t_pieces]   # many overlapping windows
        val += [make_windows(p) for p in v_pieces]
    return np.concatenate(train), np.concatenate(val)


def main(seed=0):
    train_w, val_w = load_split(TRAIN_FILES)
    norm = Normalizer().fit(train_w)
    print(f"train {len(train_w)} windows, validation {len(val_w)} windows")

    model, history = train_autoencoder(norm.transform(train_w), norm.transform(val_w), seed=seed)
    threshold = pick_threshold(window_score(reconstruction_error(model, norm.transform(val_w))))
    save_detector("models/autoencoder.pt", model, norm, threshold, LATENT)

    Path("results").mkdir(exist_ok=True)
    plt.plot(history["train"], label="train")
    plt.plot(history["val"], label="validation")
    plt.xlabel("epoch"); plt.ylabel("mean squared error"); plt.yscale("log"); plt.legend()
    plt.savefig("results/loss.png", dpi=120)

    _, test = load_csv(TEST_FILE)
    w, y, kinds = build_eval_set(test, np.random.default_rng(seed))
    print(f"test: {len(w)} windows from {TEST_FILE}, {y.sum()} anomalous")

    ae_scores = window_score(reconstruction_error(model, norm.transform(w)))
    print_report("autoencoder", report(ae_scores, y, kinds, threshold))

    det = StatDetector().fit(train_w)
    base_threshold = pick_threshold(det.score(val_w))
    print_report("statistical baseline", report(det.score(w), y, kinds, base_threshold))


if __name__ == "__main__":
    main()
