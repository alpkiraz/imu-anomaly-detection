# imu-anomaly-detection

Fault detection on real 100 Hz IMU data (MPU6500 on an ESP32), comparing a PyTorch
1D-convolutional autoencoder, a statistical baseline and simple physics rules, and
measuring where each one is blind.

The data comes from my own recordings, made with
[imu-ground-station](https://github.com/alpkiraz/imu-ground-station) and
[esp32-imu-telemetry](https://github.com/alpkiraz/esp32-imu-telemetry): seven sessions,
16 minutes and about 96,500 samples of normal handling (still, roll, pitch, yaw,
shaking, walking). Faults are injected into the clean data, so every window has a
known label: spike, vibration, stuck sensor and gyro bias.

## Results

The detectors were trained on three recordings and developed with a fourth
(`normal_04.csv`). Then the code, weights and thresholds were frozen, the
[plan](docs/confirmation.md) was published, and three new recordings were made for the
numbers below. Each method gets the same false-alarm budget, so the only question is how
many faults it catches with it. Recall per fault kind, mean over the three new recordings:

| Method | Bias | Spike | Stuck | Vibration (40 Hz) | Mean |
|---|---|---|---|---|---|
| Statistical baseline | 0.03 | 0.57 | 0.10 | 0.04 | 0.19 |
| Autoencoder | 0.01 | 0.79 | 0.03 | 0.92 | 0.44 |
| Spike rule | 0.01 | 0.98 | 0.00 | 0.91 | 0.47 |
| Stuck rule | 0.00 | 0.00 | **0.99** | 0.00 | 0.25 |
| Bias rule | 0.08 | 0.00 | 0.22 | 0.00 | 0.08 |
| **Combined** (autoencoder + 3 rules) | **0.09** | **0.99** | 0.96 | **0.94** | **0.75** |

*At a 1 % false-alarm rate, mean of 10 random fault placements per recording.*

The combination beat the best single method on all three recordings:

| Recording | Pace | Combined | Best single method |
|---|---|---:|---:|
| `confirm_01.csv` | slow | 0.73 | 0.44 (spike rule) |
| `confirm_02.csv` | fast | 0.75 | 0.49 (spike rule) |
| `confirm_03.csv` | mixed | 0.75 | 0.49 (spike rule) |
| `normal_04.csv` (used during development) | mixed | 0.70 | 0.50 (spike rule) |

A gyro bias is still mostly missed: only the parts where the board lies still can show it.

<img src="docs/roc.png" width="420" alt="ROC curves of all methods on the development recording">

*ROC curves on the development recording, `normal_04.csv`.*

### Where each detector is blind

The 40 Hz vibration in the table turned out to be easy for the spike rule. Sampled at
100 Hz, a 40 Hz sine moves 144° per sample, so it often jumps and comes straight
back, which is what the rule looks for. Repeating the test at every frequency
from 2 to 48 Hz:

<img src="docs/vibration_sweep.png" width="560" alt="Recall per vibration frequency">

- **Spike rule:** 0.28 or less up to 22 Hz, then 0.93 or more from 24 Hz up.
- **Autoencoder:** almost blind below 10 Hz, 0.83–0.84 from 16 Hz up. A likely reason is
  that slow vibration resembles normal handling; I have not tested that separately. The
  network was never told what vibration is.

These edges hold for the injected vibration of 30 °/s (and 0.3 g), not for every vibration.
For the spike rule the edge can be predicted. The largest one-sample out-and-back of a
sine with amplitude A is `A · (1 − cos(2πf / fs))`, and the rule alarms when that exceeds
its threshold (25.4 °/s at a 1 % false-alarm rate). A stronger vibration is therefore
seen from a lower frequency on:

| Gyro amplitude | Predicted edge | Measured (recall ≥ 0.5, 2 Hz steps) |
|---:|---:|---:|
| 15 °/s | 37.1 Hz | 38 Hz |
| 30 °/s | 22.5 Hz | 24 Hz |
| 60 °/s | 15.2 Hz | 16 Hz |
| 120 °/s | 10.5 Hz | 14 Hz |

The accelerometer amplitude was scaled along with the gyro. The formula ignores hand motion
and noise.

The two blind spots are different, which is why they are combined.

## What I found

- **Reconstruction error sees unusual shapes, not wrong values.** A stuck sensor
  draws a flat line, which looks like a board lying still and is the easiest thing to
  rebuild (autoencoder AUC 0.48). A gyro bias of 5 °/s is a small, plausible offset
  next to real motion (AUC 0.51). Both needed physics instead:
  - a real sensor is never noise-free, so six identical values in a row mean "stuck".
    This did not happen once in 96,500 real samples;
  - when the board is still, the gyro must read its resting bias,
    about (−0.95, +0.8, +0.14) °/s in the last six recordings. The bias rule catches 100 % of
    biased windows while the board is still, with no false alarms. During motion the
    offset is hidden, which is why real systems estimate gyro bias continuously as a
    Kalman filter state.
- **A spike is diluted 1:100 in a window's average error**, so the autoencoder is
  unreliable on it at a 1 % false-alarm rate: recall 0.02 on `normal_04.csv`, 0.66 to 0.96
  on the new recordings. The spike rule stays at 0.96 or more. It uses inertia: the
  rotation rate cannot jump away and straight back within one 10 ms sample.
- **Distribution shift is the main source of false alarms.** Trained on the first
  30 s of one recording and tested on the rest, the baseline raised alarms on 27 % of
  normal windows. All of them came from fast shaking, which the training part did not
  contain. Three more recordings with varied motion brought this down to 4 %.
- **The sensor saturates.** The MPU6500 runs at its default range (±250 °/s, ±2 g),
  and hard shaking clips the gyro in 9–11 % of samples. Windows with three or more
  samples at the limit are reported as "out of range" and not scored (23 % of
  `normal_04.csv`, and 1 %, 7 % and 29 % of the new recordings).
- **Validation by 10 s blocks, not random windows.** Windows overlap by 90 %, so random
  validation windows would be near-copies of training windows.

## Known limitations

- **`normal_04.csv` influenced the design.** I added the spike rule and the saturation gate
  after seeing results on it. The frequency sweep and the ROC curves still use it; the
  results table does not.
- **Faults are synthetic.** They were injected into real recordings. I have not yet
  checked the detectors on real faults.
- **False alarms are too high at the deployed thresholds.** The combined detector
  flags 3.8 %, 10.6 % and 7.6 % of normal windows in the new recordings. The autoencoder threshold, taken from the
  validation blocks, is too low for new recordings, even the slow one. Combining scores by dividing each by its own threshold also assumes
  that every threshold is calibrated on the same kind of data.
- **The data is small.** It is about 16 minutes from one board, one person and one
  room. On `normal_04.csv` the precision is low (0.03–0.04) because only 1.6 % of windows contain a
  fault, so even a 1 % false-alarm rate outnumbers real alarms.
- **The fixed-budget table reads its thresholds from the test set**, so it compares
  methods. It does not promise how a deployed system would perform.

## How it works

| File | What it does |
|---|---|
| `anomaly/data.py` | reads ground-station CSVs, splits at time gaps, cuts 1 s windows (stride 0.5 s), normalizes per channel, splits into 10 s train/validation blocks |
| `anomaly/inject.py` | spike, 40 Hz vibration, stuck sensor and gyro bias, with per-sample labels |
| `anomaly/baseline.py` | 14 features per window (std, largest jump, gyro-vs-accelerometer angle change), robust z-score (median/MAD) |
| `anomaly/model.py` | conv autoencoder: 100 × 6 window → 16 × 13 code → 100 × 6 |
| `anomaly/train.py` | Adam, MSE, keeps the best validation epoch; score = error of the worst channel |
| `anomaly/rules.py` | stuck, spike (one-sample out-and-back), still-board bias, saturation |
| `anomaly/combine.py` | each score divided by its own threshold, largest wins, and the name of the detector that alarmed |
| `anomaly/metrics.py`, `anomaly/sweep.py` | precision/recall/F1/AUC, recall at a fixed false-alarm rate, frequency sweep |

<img src="docs/loss.png" width="380" alt="Training and validation loss">

## Run

```
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install numpy scikit-learn matplotlib pytest
.venv/Scripts/python -m pytest                         # 61 tests

.venv/Scripts/python -m scripts.run_baseline           # baseline on one recording
.venv/Scripts/python -m scripts.run_autoencoder        # trains models/autoencoder.pt (~15 s on a laptop CPU)
.venv/Scripts/python -m scripts.run_all                # every method on normal_04.csv
.venv/Scripts/python -m scripts.confirm run "data/confirm_*.csv"   # the results table (~40 s)
.venv/Scripts/python -m scripts.sweep_vibration        # recall per vibration frequency
```

Tests run on every push with GitHub Actions on Linux, using CPU-only PyTorch.
