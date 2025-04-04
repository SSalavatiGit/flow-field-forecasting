import numpy as np
from scipy.linalg import norm


def relative_error_per_channel(reference, prediction):
    """Relative L2 error in percent, per snapshot and channel.

    reference and prediction are (nt, nch, ...) shaped.
    """
    nt, nch = reference.shape[0], reference.shape[1]
    err = np.zeros((nt, nch))
    for ch in range(nch):
        for t in range(nt):
            err[t, ch] = norm(reference[t, ch] - prediction[t, ch]) \
                / norm(reference[t, ch]) * 100
    return err


def relative_error(reference, prediction):
    """Relative L2 error in percent per snapshot, all channels together."""
    nt = reference.shape[0]
    err = np.zeros(nt)
    for t in range(nt):
        err[t] = norm(reference[t] - prediction[t]) / norm(reference[t]) * 100
    return err
