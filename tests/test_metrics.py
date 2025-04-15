import numpy as np

from src.metrics import relative_error, relative_error_per_channel


def test_zero_error_for_identical_arrays():
    data = np.random.default_rng(0).normal(size=(10, 3, 8, 8))

    err = relative_error_per_channel(data, data)
    assert err.shape == (10, 3)
    np.testing.assert_allclose(err, 0.0)

    np.testing.assert_allclose(relative_error(data, data), 0.0)


def test_known_error():
    reference = np.ones((5, 2, 4, 4))
    prediction = np.ones((5, 2, 4, 4)) * 1.1  # 10% off everywhere

    err = relative_error_per_channel(reference, prediction)
    np.testing.assert_allclose(err, 10.0, rtol=1e-10)
