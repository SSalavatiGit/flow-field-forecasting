"""Default settings for the whole pipeline, in one place."""

from dataclasses import dataclass, field


@dataclass
class Config:
    # data
    coarse_data_path: str = 'data/coarse_snapshots.npz'
    coarse_key: str = 'B1V1_coarseCoarse'
    fine_data_path: str = 'data/fine_snapshots.npy'
    n_channels: int = 7
    window_size: int = 21
    skip_snapshots: int = 180  # initial transient, not useful for training

    # autoencoders
    filters: list = field(default_factory=lambda: [128, 64, 32, 16, 8, 4, 2, 1])
    batch_size: int = 128
    lr: float = 1e-3
    epochs: int = 100000
    patience: int = 200

    # latent transformer
    d_model: int = 512
    nhead: int = 32
    num_layers: int = 3
    dim_feedforward: int = 2048
    dropout: float = 0.2
    transformer_lr: float = 1e-4
    transformer_batch_size: int = 100
    transformer_epochs: int = 10000
    transformer_patience: int = 100
    test_size: float = 0.2

    # super resolution
    sr_filters: list = field(default_factory=lambda: [20, 40, 60, 70, 80, 100, 120, 140])
    sr_kernel_size: int = 3
