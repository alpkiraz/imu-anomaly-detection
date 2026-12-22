"""Step 5: at which vibration frequencies is each detector blind?

The test so far used one frequency, 40 Hz. At 100 Hz sampling a 40 Hz sine moves
0.4 of a cycle per sample, so it changes direction at almost every sample: exactly
what the spike rule looks for. Here the same vibration is injected at many
frequencies, and recall is measured for each one at a fixed false-alarm rate.
"""
import numpy as np

from anomaly.data import make_windows
from anomaly.inject import vibration, window_labels
from anomaly.rules import is_saturated


def phase_step_deg(freq_hz: float, rate_hz: float = 100.0) -> float:
    """How far the sine moves between two samples, in degrees (0-180, folded).

    Above 90 deg the next sample is more likely on the other side: the signal zig-zags.
    """
    step = 360.0 * freq_hz / rate_hz % 360.0
    return min(step, 360.0 - step)                                             # BOŞLUK 1


def vibration_recall_by_frequency(x, score_fns, freqs, rng, repeats=20, false_alarm=0.01,
                                  length_s=(1.0, 2.0), rate_hz=100.0, size=100, stride=50):
    """For each frequency, recall of every detector on windows with that vibration.

    score_fns: {name: function(windows) -> scores}. The threshold of each detector is
    set on the clean recording so that `false_alarm` of its windows are flagged.
    Saturated windows are left out, as in run_all.
    Returns {name: [recall per frequency]}.
    """
    clean = make_windows(x, size, stride)
    clean = clean[~is_saturated(clean)]
    thresholds = {n: np.quantile(f(clean), 1 - false_alarm) for n, f in score_fns.items()}

    starts = [int(rng.integers(0, len(x) - int(length_s[1] * rate_hz))) for _ in range(repeats)]
    lengths = [int(rng.uniform(*length_s) * rate_hz) for _ in range(repeats)]
    out = {n: [] for n in score_fns}
    for f_hz in freqs:
        windows = []
        for start, length in zip(starts, lengths):     # same places for every frequency
            xv, yv = vibration(x, start, length, freq_hz=f_hz)
            w = make_windows(xv, size, stride)
            keep = (window_labels(yv, size, stride) == 1) & ~is_saturated(w)
            windows.append(w[keep])
        windows = np.concatenate(windows)
        for n, f in score_fns.items():
            out[n].append(float((f(windows) > thresholds[n]).mean()))           # BOŞLUK 2
    return out
