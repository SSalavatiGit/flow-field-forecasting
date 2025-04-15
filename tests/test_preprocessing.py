import numpy as np

from src.preprocessing import make_time_windows, scale_channels, unscale_channels


def test_scale_channels_range():
    rng = np.random.default_rng(0)
    data = rng.normal(loc=5.0, scale=3.0, size=(50, 7, 8, 32))

    scaled, params = scale_channels(data)

    assert scaled.shape == data.shape
    assert scaled.min() >= 0.0
    assert scaled.max() <= 1.0
    # every channel should actually reach the bounds
    for ch in range(7):
        assert np.isclose(scaled[:, ch].min(), 0.0)
        assert np.isclose(scaled[:, ch].max(), 1.0)


def test_scale_channels_are_independent():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(30, 3, 4, 4))
    data[:, 1] *= 100  # one channel with a much larger range

    scaled, _ = scale_channels(data)

    # the large channel must not squash the others
    assert np.isclose(scaled[:, 0].max(), 1.0)
    assert np.isclose(scaled[:, 2].max(), 1.0)


def test_unscale_roundtrip():
    rng = np.random.default_rng(2)
    data = rng.normal(loc=-2.0, scale=10.0, size=(40, 5, 6, 6))

    scaled, params = scale_channels(data)
    restored = unscale_channels(scaled, params)

    np.testing.assert_allclose(restored, data, rtol=1e-10)


def test_make_time_windows_shape():
    data = np.zeros((100, 7, 8, 32))
    windowed = make_time_windows(data, window_size=21)
    assert windowed.shape == (80, 7, 21, 8, 32)


def test_make_time_windows_content():
    nt = 30
    data = np.arange(nt, dtype=float)[:, None, None, None] * np.ones((nt, 2, 3, 3))
    windowed = make_time_windows(data, window_size=5)

    # window t should contain snapshots t .. t+4 along the window axis
    for t in [0, 7, 25]:
        np.testing.assert_array_equal(windowed[t, 0, :, 0, 0], np.arange(t, t + 5))
