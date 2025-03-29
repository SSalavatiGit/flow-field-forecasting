"""CNN that upsamples the coarse snapshots (8x32) to the fine grid (64x256)."""

import torch.nn as nn

DEFAULT_SR_FILTERS = [20, 40, 60, 70, 80, 100, 120, 140]


class SuperResolution(nn.Module):
    """Three bilinear upsampling steps (x2 each) with convolutions in between."""

    def __init__(self, n_channels=7, filters=None, kernel_size=3):
        super().__init__()
        f = filters or DEFAULT_SR_FILTERS
        padding = (kernel_size - 1) // 2

        self.relu = nn.ReLU()
        self.up = nn.UpsamplingBilinear2d(scale_factor=(2, 2))

        self.conv1 = nn.Conv2d(n_channels, f[0], kernel_size=kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(f[0], f[1], kernel_size=kernel_size, padding=padding)
        self.conv3 = nn.Conv2d(f[1], f[2], kernel_size=kernel_size, padding=padding)
        self.conv4 = nn.Conv2d(f[2], f[3], kernel_size=kernel_size, padding=padding)
        self.conv5 = nn.Conv2d(f[3], f[4], kernel_size=kernel_size, padding=padding)
        self.conv6 = nn.Conv2d(f[4], f[5], kernel_size=kernel_size, padding=padding)
        self.conv7 = nn.Conv2d(f[5], f[6], kernel_size=kernel_size, padding=padding)
        self.conv8 = nn.Conv2d(f[6], f[7], kernel_size=kernel_size, padding=padding)
        self.conv9 = nn.Conv2d(f[7], n_channels, kernel_size=kernel_size, padding=padding)

    def forward(self, x):
        # (8, 32) -> (16, 64)
        x = self.up(x)
        x = self.relu(x)
        x = self.conv1(x)

        x = self.relu(x)
        x = self.conv2(x)

        x = self.relu(x)
        x = self.conv3(x)

        # (16, 64) -> (32, 128)
        x = self.up(x)
        x = self.relu(x)
        x = self.conv4(x)

        x = self.relu(x)
        x = self.conv5(x)

        x = self.relu(x)
        x = self.conv6(x)

        # (32, 128) -> (64, 256)
        x = self.up(x)
        x = self.conv7(x)

        x = self.relu(x)
        x = self.conv8(x)

        x = self.relu(x)
        x = self.conv9(x)

        return x
