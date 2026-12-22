"""Step 5: at which vibration frequencies is each detector blind?

The test so far used one frequency, 40 Hz. At 100 Hz sampling a 40 Hz sine moves
0.4 of a cycle per sample, so it often jumps and comes straight back: what the
spike rule looks for. How large that excursion is depends on frequency AND
amplitude, see out_and_back_edge_hz(). Here the same vibration is injected at many
frequencies, and recall is measured for each one at a fixed false-alarm rate.
"""
import numpy as np

from anomaly.data import make_windows
from anomaly.inject import vibration, window_labels
from anomaly.rules import is_saturated


def phase_step_deg(freq_hz: float, rate_hz: float = 100.0) -> float:
    """How far the sine moves between two samples, in degrees (0-180, folded)."""
    step = 360.0 * freq_hz / rate_hz % 360.0
    return min(step, 360.0 - step)                                             # BOŞLUK 1


def out_and_back_edge_hz(amplitude, threshold, rate_hz: float = 100.0) -> float:
    """Lowest vibration frequency the spike rule can see, or nan if it sees none.

    A sampled sine A*sin(2*pi*f*t) is largest as a one-sample excursion when a sample
    sits on the peak: the step in and the step out are both A * (1 - cos(2*pi*f/rate)).
    The rule alarms when that exceeds its threshold, so a stronger vibration is seen
    from a lower frequency on. Motion and noise are ignored here.
    """
    c = 1.0 - threshold / amplitude
    return float(np.arccos(c) / (2 * np.pi) * rate_hz) if c >= -1.0 else float("nan")


def vibration_recall_by_frequency(x, score_fns, freqs, rng, repeats=20, false_alarm=0.01,
                                  length_s=(1.0, 2.0), rate_hz=100.0, size=100, stride=50,
                                  gyro_dps=30.0, accel_g=0.3):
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
            xv, yv = vibration(x, start, length, accel_g, gyro_dps, f_hz)
            w = make_windows(xv, size, stride)
            keep = (window_labels(yv, size, stride) == 1) & ~is_saturated(w)
            windows.append(w[keep])
        windows = np.concatenate(windows)
        for n, f in score_fns.items():
            out[n].append(float((f(windows) > thresholds[n]).mean()))           # BOŞLUK 2
    return out
