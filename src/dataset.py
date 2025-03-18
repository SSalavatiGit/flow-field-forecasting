import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split


class SnapshotDataset(Dataset):
    """Thin wrapper so the (windowed) snapshot arrays work with DataLoader."""

    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)


def make_loaders(data, batch_size=128, train_fraction=0.8, seed=None):
    """Split the data into train/validation loaders."""
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(np.copy(data)).float()

    dataset = SnapshotDataset(data)
    train_size = int(train_fraction * len(dataset))
    val_size = len(dataset) - train_size

    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)

    train_set, val_set = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
