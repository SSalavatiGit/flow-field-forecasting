import numpy as np
import torch

from src.models import LatentTransformer, SuperResolution, build_cae_stack
from src.prediction import decode_stack, encode_stack, rollout, split_windows


def test_cae_stack_shapes():
    stack = build_cae_stack()
    x = torch.randn(2, 7, 21, 8, 32)

    expected = [(2, 128, 21, 5, 17), (2, 64, 21, 2, 8), (2, 1, 21, 1, 7)]
    h = x
    for model, shape in zip(stack, expected):
        h = model.encode(h)
        assert h.shape == shape

    for model in reversed(stack):
        h = model.decode(h)
    assert h.shape == x.shape


def test_encode_decode_stack_roundtrip_shapes():
    stack = build_cae_stack()
    data = np.random.default_rng(0).normal(size=(4, 7, 21, 8, 32)).astype(np.float32)

    latent = encode_stack(stack, data, batch_size=2)
    assert latent.shape == (4, 1, 21, 1, 7)

    restored = decode_stack(stack, latent, batch_size=2)
    assert restored.shape == data.shape


def test_transformer_output_shape():
    model = LatentTransformer(input_dim=7, output_dim=7, d_model=32, nhead=4,
                              num_layers=1, dim_feedforward=64)
    x = torch.randn(4, 20, 7)
    assert model(x).shape == (4, 7)


def test_super_resolution_shape():
    model = SuperResolution()
    x = torch.randn(2, 7, 8, 32)
    assert model(x).shape == (2, 7, 64, 256)


def test_split_windows():
    latent = np.random.default_rng(0).normal(size=(10, 21, 7))
    X, y = split_windows(latent)

    assert X.shape == (10, 20, 7)
    assert y.shape == (10, 7)
    np.testing.assert_array_equal(y, latent[:, -1, :])
    np.testing.assert_array_equal(X, latent[:, :-1, :])


class _OldestStep(torch.nn.Module):
    """Fake model that returns the oldest entry of the window.

    If the rollout slides its window correctly we should see the initial
    window played back one entry at a time.
    """

    def forward(self, x):
        return x[:, 0, :]


def test_rollout_slides_the_window():
    window = torch.arange(5.0).reshape(1, 5, 1)
    preds = rollout(_OldestStep(), window, n_steps=5)

    assert preds.shape == (5, 1)
    np.testing.assert_allclose(preds[:, 0], [0.0, 1.0, 2.0, 3.0, 4.0])
