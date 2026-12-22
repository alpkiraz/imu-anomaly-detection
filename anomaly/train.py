"""Step 3: train the autoencoder and turn its reconstruction error into a score."""
import numpy as np
import torch

from anomaly.model import ConvAutoencoder


def train_autoencoder(train_w: np.ndarray, val_w: np.ndarray, epochs: int = 40,
                      batch_size: int = 64, lr: float = 1e-3, latent: int = 16,
                      seed: int = 0, log=print):
    """train_w, val_w: NORMALIZED windows (M, T, C), float32.

    Returns (model, history) where history = {"train": [...], "val": [...]} holds the
    mean squared error per epoch. The model is returned in eval mode, with the weights
    of the epoch that had the lowest validation error.
    """
    torch.manual_seed(seed)
    model = ConvAutoencoder(channels=train_w.shape[2], latent=latent)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X = torch.from_numpy(train_w)
    V = torch.from_numpy(val_w)
    history = {"train": [], "val": []}
    best_val, best_state = float("inf"), None

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(X))                  # new random order every epoch
        total = 0.0
        for i in range(0, len(X), batch_size):
            batch = X[order[i:i + batch_size]]
            loss = ((model(batch) - batch) ** 2).mean()                        # BOŞLUK 4
            opt.zero_grad()                             # forget the previous batch's gradients
            loss.backward()                                          # compute new gradients     # BOŞLUK 5
            opt.step()                                  # move the weights a little
            total += loss.item() * len(batch)
        history["train"].append(total / len(X))

        model.eval()
        with torch.no_grad():                                       # no gradients needed to just measure  # BOŞLUK 6
            val_loss = ((model(V) - V) ** 2).mean().item()
        history["val"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if log and (epoch + 1) % 5 == 0:
            log(f"epoch {epoch + 1:3d}  train {history['train'][-1]:.4f}  val {val_loss:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def reconstruction_error(model, windows: np.ndarray) -> np.ndarray:
    """Squared error per sample and channel, shape (M, T, C). windows are normalized."""
    with torch.no_grad():
        x = torch.from_numpy(windows)
        return ((model(x) - x) ** 2).numpy()


def window_score(err: np.ndarray) -> np.ndarray:
    """One number per window: the error of the WORST channel, averaged over time.

    Averaging over all channels would hide a fault on one axis among five healthy
    ones; taking the worst channel keeps it visible.
    """
    return err.mean(axis=1).max(axis=1)                                        # BOŞLUK 7
