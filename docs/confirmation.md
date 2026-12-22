# Confirmation test: plan

Written before the recordings below existed.

**Why.** The combined detector reached a mean recall of 0.72 at a 1 % false-alarm rate on
`normal_04.csv`. The models were not trained on that recording, but the spike rule and the
saturation gate were added after looking at results on it, so the number may be optimistic.

**What is frozen.** The code of every detector, the fault injection, the metric, the trained
weights, the training recordings and the test script. `docs/frozen.json` holds their SHA-256
hashes, and `scripts/confirm.py run` refuses to start if one of them has changed.

**New data.** Three recordings of about 140 s, with the same board, sensor range and rate:

| File | Pace |
|---|---|
| `confirm_01.csv` | slow |
| `confirm_02.csv` | fast and hard |
| `confirm_03.csv` | mixed, held by another person if possible |

Each contains the motions of the earlier recordings, in a different order: still on the table,
roll, pitch, yaw on the table, light and hard shaking, walking.

**When a recording is repeated.** Only when `scripts/confirm.py check` reports a technical
problem: shorter than 120 s, a gap in time, still for less than 10 % or more than 30 % of the
time, more than half of it at the range limit, or almost no rotation about an axis. The check
runs before any detector does. After `run`, no recording is dropped or replaced.

**Measure.** Recall at a 1 % false-alarm rate, averaged over the four fault kinds, for each
recording. Fault positions are random, so it is averaged over 10 draws. Measured the same way,
`normal_04.csv` gives 0.70 for the combination and 0.50 for the best single method.

**Decision.**
- The claim "the combination beats the best single method" holds only if it does so on all
  three recordings. The best single method is picked separately on each recording, which
  favours the single methods.
- The mean and range over the three recordings replace the 0.72 in the README, whether they
  are higher or lower.

**What this does not test.** Real faults, other boards, other sensor ranges.
