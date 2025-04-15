import numpy as np
import torch

from src.dataset import SnapshotDataset, make_loaders


def test_snapshot_dataset():
    data = torch.arange(10.0).reshape(5, 2)
    ds = SnapshotDataset(data)

    assert len(ds) == 5
    assert torch.equal(ds[3], data[3])


def test_make_loaders_split():
    data = np.random.default_rng(0).normal(size=(100, 7, 21, 8, 32)).astype(np.float32)
    train_loader, val_loader = make_loaders(data, batch_size=16, seed=42)

    n_train = sum(len(b) for b in train_loader)
    n_val = sum(len(b) for b in val_loader)

    assert n_train == 80
    assert n_val == 20


def test_make_loaders_batch_shape():
    data = np.zeros((40, 7, 21, 8, 32), dtype=np.float32)
    train_loader, _ = make_loaders(data, batch_size=8, seed=0)

    batch = next(iter(train_loader))
    assert batch.shape == (8, 7, 21, 8, 32)
    assert batch.dtype == torch.float32
