"""Save and load a trained detector: weights, normalizer statistics and threshold together."""
from pathlib import Path

import numpy as np
import torch

from anomaly.data import Normalizer
from anomaly.model import ConvAutoencoder


def save_detector(path, model, normalizer, threshold, latent):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "mean": normalizer.mean, "std": normalizer.std,
                "threshold": threshold, "latent": latent}, path)


def load_detector(path):
    d = torch.load(path, weights_only=False)
    model = ConvAutoencoder(channels=len(d["mean"]), latent=d["latent"])
    model.load_state_dict(d["state"])
    model.eval()
    norm = Normalizer()
    norm.mean, norm.std = np.asarray(d["mean"]), np.asarray(d["std"])
    return model, norm, d["threshold"]
