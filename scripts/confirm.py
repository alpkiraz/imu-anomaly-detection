"""Confirmation test on new recordings, with every rule, weight and threshold frozen.

normal_04.csv influenced the design, so its result may be optimistic. The plan in
docs/confirmation.md was fixed before the new recordings existed. In order:

    python -m scripts.confirm freeze                     # once, before recording
    python -m scripts.confirm check  data/confirm_*.csv  # technical quality only, no scores
    python -m scripts.confirm run    data/confirm_*.csv  # the result, whatever it is
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from anomaly.data import MAX_GAP_S, load_csv, make_windows
from anomaly.metrics import recall_at_false_alarm
from anomaly.rules import is_saturated, is_still
from scripts.run_all import eval_set, fit_detectors, scorable
from scripts.run_autoencoder import TRAIN_FILES

MANIFEST = Path("docs/frozen.json")
FROZEN = [f"anomaly/{m}.py" for m in ("baseline", "combine", "data", "dataset", "inject", "io",
                                      "metrics", "model", "rules", "train")]
FROZEN += ["scripts/run_autoencoder.py", "scripts/run_all.py", "scripts/confirm.py",
           "models/autoencoder.pt", *TRAIN_FILES]
SEEDS = range(10)            # fault positions are random: average over 10 draws
FALSE_ALARM = 0.01


def file_hash(path):
    data = Path(path).read_bytes()
    if Path(path).suffix != ".pt":
        data = data.replace(b"\r\n", b"\n")              # Git may change line endings
    return hashlib.sha256(data).hexdigest()


def changed_files():
    frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return [p for p, h in frozen.items() if not Path(p).exists() or file_hash(p) != h]


def quality_problems(t, x):
    """Reasons to repeat a recording. Looks at the signal only, never at a detector."""
    dt = np.diff(t)
    w = make_windows(x)
    problems = []
    if len(x) < 12000:
        problems.append(f"too short: {len(x) / 100:.0f} s, need 120 s")
    if ((dt > MAX_GAP_S) | (dt <= 0)).any():
        problems.append("a gap in time (reset or lost data)")
    if len(w) == 0:
        return problems
    still = is_still(w).mean()
    if not 0.10 <= still <= 0.30:
        problems.append(f"still {still:.0%} of the time, need 10-30 %")
    if is_saturated(w).mean() > 0.5:
        problems.append("more than half of it at the sensor's range limit")
    for axis, v in zip("xyz", np.percentile(np.abs(x[:, 3:]), 99, axis=0)):
        if v < 30:
            problems.append(f"almost no rotation about {axis}")
    return problems


def evaluate(x, score):
    """Recall per method and fault kind at the fixed budget, mean over the seeds."""
    runs, alarms, dropped = [], [], []
    for seed in SEEDS:
        w, y, kinds, d = scorable(*eval_set(x, np.random.default_rng(seed)))
        s = score(w)
        runs.append({m: recall_at_false_alarm(v, y, kinds, FALSE_ALARM) for m, v in s.items()})
        alarms.append((s["combined"][y == 0] > 1).mean())
        dropped.append(d)
    table = {m: {k: float(np.mean([r[m][k] for r in runs])) for k in runs[0][m]} for m in runs[0]}
    spread = float(np.std([r["combined"]["mean"] for r in runs]))
    return table, spread, float(np.mean(alarms)), float(np.mean(dropped))


def main(command, files):
    if command == "freeze":
        if MANIFEST.exists():
            sys.exit(f"{MANIFEST} already exists: the design is frozen")
        MANIFEST.write_text(json.dumps({p: file_hash(p) for p in FROZEN}, indent=2) + "\n", encoding="utf-8")
        print(f"froze {len(FROZEN)} files in {MANIFEST}; commit it before recording")
        return

    files = [f for pattern in files for f in sorted(glob.glob(pattern))]
    if not files:
        sys.exit("no recordings found")
    if command == "run" and (changed := changed_files()):
        sys.exit("changed since the freeze: " + ", ".join(changed))

    recordings, bad = {}, False
    for f in files:
        t, x = load_csv(f)
        recordings[f] = x
        problems = quality_problems(t, x)
        bad |= bool(problems)
        print(f"{f}: {len(x) / 100:.0f} s, " + ("; ".join(problems) or "OK"))
    if command == "check":
        return
    if bad:
        sys.exit("repeat the recordings that failed the check")

    score, _ = fit_detectors()
    wins, combined = 0, []
    for f, x in recordings.items():
        table, spread, alarm, dropped = evaluate(x, score)
        print(f"\n{f}: recall at {FALSE_ALARM:.0%} false alarms, mean of {len(SEEDS)} runs, "
              f"{dropped:.0%} out of range")
        print(f"{'method':<12}" + "".join(f"{c:>10}" for c in table["combined"]))
        for name, r in table.items():
            print(f"{name:<12}" + "".join(f"{v:10.2f}" for v in r.values()))
        best = max((m for m in table if m != "combined"), key=lambda m: table[m]["mean"])
        gain = table["combined"]["mean"] - table[best]["mean"]
        wins += gain > 0
        combined.append(table["combined"]["mean"])
        print(f"combined - best single ({best}): {gain:+.2f}   run-to-run std {spread:.2f}   "
              f"false alarms at deployed thresholds {alarm:.1%}")
    print(f"\ncombined better on {wins} of {len(files)} recordings, "
          f"mean recall {np.mean(combined):.2f} (range {min(combined):.2f}-{max(combined):.2f})")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("freeze", "check", "run"):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
