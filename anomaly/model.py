"""Step 3: a 1D convolutional autoencoder for IMU windows.

Input: (batch, 100 time steps, 6 channels). The encoder squeezes a window into a much
smaller code (16 numbers x 13 steps instead of 6 x 100); the decoder rebuilds the
window from the code. Trained only on normal data, the network learns to rebuild
normal motion well, and anything it has not seen badly.

Conv1d works on (batch, channels, time), so the window is transposed on the way in
and back on the way out.
"""
import torch
from torch import nn


class ConvAutoencoder(nn.Module):
    def __init__(self, channels: int = 6, latent: int = 16):
        super().__init__()
        # Each stride-2 layer halves the time axis: 100 -> 50 -> 25 -> 13.
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(64, latent, kernel_size=5, stride=2, padding=2),
        )
        # Mirror image: each ConvTranspose1d doubles the time axis: 13 -> 26 -> 52 -> 104.
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(32, channels, kernel_size=4, stride=2, padding=1),  # BOŞLUK 2
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x.transpose(1, 2))          # (B, T, C) -> (B, C, T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C). Returns the rebuilt window, same shape."""
        y = self.decoder(self.encode(x))                # (B, C, 104)
        y = y[..., :x.shape[1]]                         # cut the 4 extra steps   # BOŞLUK 3
        return y.transpose(1, 2)                        # back to (B, T, C)
