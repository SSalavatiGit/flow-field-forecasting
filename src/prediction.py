import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import SnapshotDataset


def encode_stack(models, data, batch_size=128, device='cpu'):
    """Push data through the encoders of the stacked autoencoders, in order."""
    loader = DataLoader(SnapshotDataset(data), batch_size=batch_size, shuffle=False)
    for m in models:
        m.to(device).eval()

    out = []
    with torch.no_grad():
        for batch in loader:
            x = torch.as_tensor(batch, dtype=torch.float32, device=device)
            for m in models:
                x = m.encode(x)
            out.append(x.cpu().numpy())
    return np.concatenate(out, axis=0)


def decode_stack(models, latent, batch_size=128, device='cpu'):
    """Decode latent vectors back to snapshots (models in encoding order)."""
    loader = DataLoader(SnapshotDataset(latent), batch_size=batch_size, shuffle=False)
    for m in models:
        m.to(device).eval()

    out = []
    with torch.no_grad():
        for batch in loader:
            x = torch.as_tensor(batch, dtype=torch.float32, device=device)
            for m in reversed(models):
                x = m.decode(x)
            out.append(x.cpu().numpy())
    return np.concatenate(out, axis=0)


def split_windows(latent):
    """Split latent windows into transformer inputs and targets.

    The last step of every window is the target, the rest is the input.
    (n, window, features) -> (n, window - 1, features), (n, features)
    """
    X = latent[:, :-1, :]
    y = latent[:, -1, :]
    return X, y


def rollout(model, window, n_steps, device='cpu'):
    """Autoregressive forecast: feed the model its own predictions.

    window is the (1, window_size, n_features) starting history.
    Returns an (n_steps, n_features) array.
    """
    model.to(device).eval()
    x = torch.as_tensor(window, dtype=torch.float32, device=device)

    preds = []
    with torch.no_grad():
        for _ in range(n_steps):
            next_step = model(x)  # (1, n_features)
            preds.append(next_step.cpu().numpy()[0])
            # drop the oldest step and append the prediction at the end
            x = torch.cat([x[:, 1:, :], next_step.unsqueeze(1)], dim=1)

    return np.stack(preds)
