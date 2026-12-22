import numpy as np
import torch

from anomaly.data import Normalizer
from anomaly.io import load_detector, save_detector
from anomaly.model import ConvAutoencoder


def test_save_and_load_give_the_same_detector(tmp_path):
    torch.manual_seed(0)
    model = ConvAutoencoder(latent=8).eval()
    norm = Normalizer().fit(np.random.default_rng(0).normal(size=(10, 100, 6)))
    save_detector(tmp_path / "m" / "ae.pt", model, norm, 1.5, latent=8)
    m2, n2, th = load_detector(tmp_path / "m" / "ae.pt")
    x = torch.randn(2, 100, 6)
    assert th == 1.5
    assert np.allclose(n2.mean, norm.mean)
    assert torch.allclose(model(x), m2(x))
