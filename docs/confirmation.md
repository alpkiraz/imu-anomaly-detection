# Confirmation test

The plan was written, and its commit pushed, before the recordings below existed. The
[results](#results) were added afterwards.

## Plan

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

## Results

Run once on 2026-12-22, with no frozen file changed. The claim holds: the combination beat the
best single method on all three recordings. Its mean recall is 0.75 (range 0.73 to 0.75).

```
data/confirm_01.csv: 145 s, OK
data/confirm_02.csv: 157 s, OK
data/confirm_03.csv: 178 s, OK

data/confirm_01.csv: recall at 1% false alarms, mean of 10 runs, 1% out of range
method            bias     spike     stuck vibration      mean
baseline          0.01      1.00      0.17      0.09      0.32
autoencoder       0.01      0.66      0.00      0.90      0.39
spike rule        0.01      0.98      0.00      0.78      0.44
stuck rule        0.00      0.00      0.99      0.00      0.25
bias rule         0.07      0.00      0.24      0.00      0.08
combined          0.08      0.99      0.94      0.90      0.73
combined - best single (spike rule): +0.29   run-to-run std 0.02   false alarms at deployed thresholds 3.8%

data/confirm_02.csv: recall at 1% false alarms, mean of 10 runs, 7% out of range
method            bias     spike     stuck vibration      mean
baseline          0.00      0.01      0.00      0.00      0.00
autoencoder       0.01      0.96      0.06      0.94      0.49
spike rule        0.01      0.99      0.00      0.98      0.49
stuck rule        0.00      0.00      0.99      0.00      0.25
bias rule         0.07      0.00      0.21      0.00      0.07
combined          0.08      0.99      0.96      0.98      0.75
combined - best single (spike rule): +0.26   run-to-run std 0.01   false alarms at deployed thresholds 10.6%

data/confirm_03.csv: recall at 1% false alarms, mean of 10 runs, 29% out of range
method            bias     spike     stuck vibration      mean
baseline          0.08      0.72      0.13      0.02      0.24
autoencoder       0.01      0.75      0.04      0.92      0.43
spike rule        0.01      0.96      0.00      0.98      0.49
stuck rule        0.00      0.00      0.99      0.00      0.25
bias rule         0.11      0.00      0.22      0.00      0.08
combined          0.12      0.98      0.97      0.95      0.75
combined - best single (spike rule): +0.27   run-to-run std 0.02   false alarms at deployed thresholds 7.6%

combined better on 3 of 3 recordings, mean recall 0.75 (range 0.73-0.75)
```

**Deviations and notes**
- One recording was made after the freeze and then discarded by choice, before the quality check
  and before any detector ran on it. The plan did not provide for that.
- The first `confirm_02.csv` failed the quality check (57 % of its windows were at the range
  limit) and was repeated, as planned. The new one was made last and at a more controlled pace.
- All three recordings were made by the same person.
- Gyro bias stays weak (0.08 to 0.12), because the rule can only check it while the board is
  still. The combined false-alarm rate at the deployed thresholds is 3.8 % to 10.6 %.
