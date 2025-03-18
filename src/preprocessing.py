import numpy as np
import torch


def scale_channels(data):
    """Min-max scale every channel to [0, 1], independently of the others.

    Expects (snapshot, channel, ...) shaped data. Returns the scaled array
    together with the per channel min/max so the scaling can be undone later.
    """
    flat = data.reshape(data.shape[0], data.shape[1], -1)
    scaled = np.zeros_like(flat, dtype=np.float64)

    min_vals = []
    max_vals = []
    for ch in range(flat.shape[1]):
        col = flat[:, ch, :]
        lo = np.min(col)
        hi = np.max(col)
        scaled[:, ch, :] = (col - lo) / (hi - lo)
        min_vals.append(lo)
        max_vals.append(hi)

    params = {'min_vals': min_vals, 'max_vals': max_vals}
    return scaled.reshape(data.shape), params


def unscale_channels(scaled, params):
    """Inverse of scale_channels."""
    flat = scaled.reshape(scaled.shape[0], scaled.shape[1], -1)
    out = np.zeros_like(flat, dtype=np.float64)

    for ch in range(flat.shape[1]):
        lo = params['min_vals'][ch]
        hi = params['max_vals'][ch]
        out[:, ch, :] = flat[:, ch, :] * (hi - lo) + lo

    return out.reshape(scaled.shape)


def make_time_windows(data, window_size=21):
    """Sliding windows along the time axis.

    (nt, nvar, h, w) -> (nt - window_size + 1, nvar, window_size, h, w)
    """
    windows = np.lib.stride_tricks.sliding_window_view(
        data, window_shape=(window_size,), axis=0)
    # sliding_window_view puts the window axis last, we want it after the channels
    return np.moveaxis(windows, 4, 2)
