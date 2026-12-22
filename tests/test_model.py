import numpy as np
import pytest
import torch

from anomaly.data import split_blocks
from anomaly.model import ConvAutoencoder
from anomaly.train import reconstruction_error, train_autoencoder, window_score


def test_split_blocks_every_fifth_block_is_validation():
    x = np.arange(10_000)[:, None]
    train, val = split_blocks(x, block=1000, val_every=5, val_offset=2)
    assert len(train) == 8 and len(val) == 2
    assert val[0][0, 0] == 2000 and val[1][0, 0] == 7000
    assert sum(len(p) for p in train + val) == 10_000


def test_output_has_the_same_shape_as_input():
    model = ConvAutoencoder()
    x = torch.randn(7, 100, 6)
    assert model(x).shape == (7, 100, 6)


def test_code_is_smaller_than_the_window():
    code = ConvAutoencoder(latent=16).encode(torch.randn(2, 100, 6))
    assert code.shape == (2, 16, 13)
    assert code[0].numel() < 100 * 6 / 2


def sine_windows(n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(100) / 100
    f = rng.uniform(0.5, 2.0, size=(n, 1, 6))
    phase = rng.uniform(0, 2 * np.pi, size=(n, 1, 6))
    return np.sin(2 * np.pi * f * t[None, :, None] + phase).astype(np.float32)


def test_training_learns_normal_data_and_flags_the_unusual():
    train, val = sine_windows(512, 0), sine_windows(64, 1)
    model, hist = train_autoencoder(train, val, epochs=15, log=None)
    assert len(hist["train"]) == len(hist["val"]) == 15
    assert hist["val"][-1] < 0.5 * hist["val"][0]          # it learned something
    assert not model.training                               # returned in eval mode

    normal = window_score(reconstruction_error(model, val))
    odd = val.copy()
    odd[:, :, 2] += np.sin(2 * np.pi * 40 * np.arange(100) / 100)   # 40 Hz on one channel
    unusual = window_score(reconstruction_error(model, odd))
    assert np.median(unusual) > 3 * np.median(normal)


def test_training_is_repeatable_with_the_same_seed():
    train, val = sine_windows(128, 0), sine_windows(32, 1)
    _, h1 = train_autoencoder(train, val, epochs=2, seed=5, log=None)
    _, h2 = train_autoencoder(train, val, epochs=2, seed=5, log=None)
    assert h1 == h2


def test_window_score_takes_the_worst_channel():
    err = np.zeros((2, 100, 6), np.float32)
    err[0, :, 4] = 1.0              # one bad channel all the time
    err[1, :50, :] = 0.1            # all channels a bit bad half the time
    s = window_score(err)
    assert s[0] == pytest.approx(1.0)
    assert s[1] == pytest.approx(0.05)


def test_reconstruction_error_shape_and_no_grad():
    model = ConvAutoencoder().eval()
    e = reconstruction_error(model, np.zeros((3, 100, 6), np.float32))
    assert e.shape == (3, 100, 6) and isinstance(e, np.ndarray)
