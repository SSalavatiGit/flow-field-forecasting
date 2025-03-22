"""Stacked 3D convolutional autoencoders.

The compression happens in three stages that are trained one after the
other: every stage takes the encoded output of the previous one and
squeezes it further. With the default filters the shapes go

    (7, 21, 8, 32) -> (128, 21, 5, 17) -> (64, 21, 2, 8) -> (1, 21, 1, 7)

so a window of 21 snapshots ends up as a 21 x 7 latent matrix.
"""

import torch.nn as nn

DEFAULT_FILTERS = [128, 64, 32, 16, 8, 4, 2, 1]


def _activation(leaky, neg_slope):
    if leaky:
        return nn.LeakyReLU(negative_slope=neg_slope)
    return nn.ReLU(inplace=False)


class CAE1(nn.Module):
    """First stage, works directly on the physical snapshots."""

    def __init__(self, n_channels=7, filters=None, leaky=True, neg_slope=0.01, bias=True):
        super().__init__()
        f = filters or DEFAULT_FILTERS
        self.relu = _activation(leaky, neg_slope)

        # (7, 21, 8, 32) -> (128, 21, 5, 17)
        self.conv1_1 = nn.Conv3d(n_channels, f[0], kernel_size=(3, 2, 2),
                                 stride=(1, 2, 2), padding=(1, 1, 1), bias=bias)
        self.conv1_2 = nn.Conv3d(f[0], f[0], 1, stride=1, padding=0, bias=bias)

        self.deconv1_2 = nn.ConvTranspose3d(f[0], f[0], kernel_size=(3, 2, 2), padding=1,
                                            stride=(1, 2, 2), output_padding=(0, 0, 0), bias=bias)
        self.deconv1_1 = nn.ConvTranspose3d(f[0], n_channels, 1, stride=1,
                                            padding=0, output_padding=0, bias=bias)

    def encode(self, x):
        x = self.relu(self.conv1_1(x))
        x = self.relu(self.conv1_2(x))
        return x

    def decode(self, x):
        x = self.relu(self.deconv1_2(x))
        x = self.deconv1_1(x)
        return x

    def forward(self, x):
        return self.decode(self.encode(x))


class CAE2(nn.Module):
    """Second stage, halves the channels and shrinks the spatial dims."""

    def __init__(self, filters=None, leaky=True, neg_slope=0.01, bias=True):
        super().__init__()
        f = filters or DEFAULT_FILTERS
        self.relu = _activation(leaky, neg_slope)

        # (128, 21, 5, 17) -> (64, 21, 2, 8)
        self.conv2_1 = nn.Conv3d(f[0], f[1], kernel_size=(3, 2, 2),
                                 stride=(1, 1, 1), padding=(1, 0, 0), bias=bias)
        self.conv2_2 = nn.Conv3d(f[1], f[1], kernel_size=(3, 2, 2),
                                 stride=(1, 2, 2), padding=(1, 0, 0), bias=bias)
        self.conv2_3 = nn.Conv3d(f[1], f[1], 1, stride=1, padding=0, bias=bias)

        self.deconv2_1 = nn.ConvTranspose3d(f[1], f[1], kernel_size=(3, 3, 3), padding=(1, 0, 0),
                                            stride=(1, 2, 2), output_padding=(0, 0, 0), bias=bias)
        self.deconv2_2 = nn.ConvTranspose3d(f[1], f[1], 1, stride=1,
                                            padding=0, output_padding=0, bias=bias)
        self.deconv2_3 = nn.ConvTranspose3d(f[1], f[0], 1, stride=1,
                                            padding=0, output_padding=0, bias=bias)

    def encode(self, x):
        x = self.relu(self.conv2_1(x))
        x = self.relu(self.conv2_2(x))
        x = self.relu(self.conv2_3(x))
        return x

    def decode(self, x):
        x = self.relu(self.deconv2_1(x))
        x = self.relu(self.deconv2_2(x))
        x = self.deconv2_3(x)
        return x

    def forward(self, x):
        return self.decode(self.encode(x))


class CAE3(nn.Module):
    """Third stage, squeezes the channel dimension down to 1 with 1x1 convs."""

    def __init__(self, filters=None, leaky=True, neg_slope=0.01, bias=True):
        super().__init__()
        f = filters or DEFAULT_FILTERS
        self.relu = _activation(leaky, neg_slope)

        # (64, 21, 2, 8) -> (64, 21, 1, 7)
        self.conv_in = nn.Conv3d(f[1], f[1], kernel_size=(3, 2, 2),
                                 stride=(1, 1, 1), padding=(1, 0, 0), bias=bias)

        # chain of 1x1 convolutions: 64 -> 64 -> 32 -> ... -> 1
        transitions = [(f[1], f[1])]
        for i in range(1, len(f) - 1):
            transitions.append((f[i], f[i]))
            transitions.append((f[i], f[i + 1]))

        self.enc_chain = nn.ModuleList(
            [nn.Conv3d(c_in, c_out, 1, stride=1, padding=0, bias=bias)
             for c_in, c_out in transitions])

        # decoder mirrors the encoder
        self.dec_chain = nn.ModuleList(
            [nn.ConvTranspose3d(c_out, c_in, 1, stride=1, padding=0, output_padding=0, bias=bias)
             for c_in, c_out in reversed(transitions)])

        self.deconv_out = nn.ConvTranspose3d(f[1], f[1], kernel_size=(3, 2, 2),
                                             padding=(1, 0, 0), stride=(1, 1, 1),
                                             output_padding=(0, 0, 0), bias=bias)

    def encode(self, x):
        x = self.relu(self.conv_in(x))
        for conv in self.enc_chain:
            x = self.relu(conv(x))
        return x

    def decode(self, x):
        for deconv in self.dec_chain:
            x = self.relu(deconv(x))
        x = self.deconv_out(x)
        return x

    def forward(self, x):
        return self.decode(self.encode(x))


def build_cae_stack(n_channels=7, filters=None, **kwargs):
    """The three stages in the order they are applied when encoding."""
    return [CAE1(n_channels=n_channels, filters=filters, **kwargs),
            CAE2(filters=filters, **kwargs),
            CAE3(filters=filters, **kwargs)]
