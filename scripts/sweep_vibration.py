"""Recall per vibration frequency: autoencoder vs. spike rule.

    python -m scripts.sweep_vibration
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from anomaly.data import load_csv
from anomaly.io import load_detector
from anomaly.rules import SpikeRule
from anomaly.sweep import phase_step_deg, vibration_recall_by_frequency
from anomaly.train import reconstruction_error, window_score
from scripts.run_autoencoder import TEST_FILE, TRAIN_FILES, load_split

FREQS = list(range(2, 50, 2))


def main(seed=0):
    train_w, _ = load_split(TRAIN_FILES)
    model, norm, _ = load_detector("models/autoencoder.pt")
    spike = SpikeRule().fit(train_w)

    def ae(w):
        return window_score(reconstruction_error(model, norm.transform(w)))

    _, x = load_csv(TEST_FILE)
    fns = {"autoencoder": ae, "spike rule": spike.score}
    r = vibration_recall_by_frequency(x, fns, FREQS, np.random.default_rng(seed))

    print(f"{'Hz':>4} {'step':>6}" + "".join(f"{n:>13}" for n in fns))
    for i, f in enumerate(FREQS):
        print(f"{f:4d} {phase_step_deg(f):5.0f}°" + "".join(f"{r[n][i]:13.2f}" for n in fns))

    Path("results").mkdir(exist_ok=True)
    plt.figure(figsize=(6.5, 4))
    for n in fns:
        plt.plot(FREQS, r[n], marker="o", ms=3, label=n)
    plt.axvline(25, color="k", ls=":", lw=0.8)
    plt.text(25.5, 0.03, "step = 90°", fontsize=8)
    plt.xlabel("vibration frequency (Hz), sampled at 100 Hz")
    plt.ylabel("recall at 1 % false alarms")
    plt.ylim(-0.02, 1.02); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig("results/vibration_sweep.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
