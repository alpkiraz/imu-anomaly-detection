"""Step 2: a labelled test set built from clean data.

The same clean recording gets one fault injected at a time, many times over.
Every window remembers whether it contains the fault and which kind it was,
so later we can ask "how well is each kind of fault found?".
"""
import numpy as np

from anomaly.data import STRIDE, WINDOW, make_windows
from anomaly.inject import KINDS, inject_random, window_labels


def build_eval_set(x, rng, repeats=20, kinds=KINDS, size=WINDOW, stride=STRIDE,
                   length_s=(1.0, 2.0)):
    """Returns (windows (M, size, 6), labels (M,) 0/1, kind (M,) str).

    kind is the fault name for anomalous windows and "normal" for the others.
    """
    all_w, all_y, all_k = [], [], []
    for kind in kinds:
        for _ in range(repeats):
            xi, yi = inject_random(x, kind, rng, length_s)
            w = make_windows(xi, size, stride)
            y = window_labels(yi, size, stride)
            all_w.append(w)
            all_y.append(y)
            all_k.append(np.where(y==1 , kind, "normal"))                     # BOŞLUK 1
    return np.concatenate(all_w), np.concatenate(all_y), np.concatenate(all_k)
