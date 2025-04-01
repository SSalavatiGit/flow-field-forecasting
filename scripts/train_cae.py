"""Train one stage of the stacked autoencoder.

Stage 1 trains on the windowed snapshots directly, later stages train on the
encoded output of the previous (already trained) stages.
"""

import argparse
import sys

sys.path.insert(0, '.')

import numpy as np
import torch
import torch.optim as optim

from src.dataset import make_loaders
from src.models import build_cae_stack
from src.preprocessing import make_time_windows, scale_channels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data/Coarse_8to32_Baseline.npz')
    parser.add_argument('--key', default='B1V1_coarseCoarse',
                        help='array name inside the npz file')
    parser.add_argument('--stage', type=int, choices=[1, 2, 3], default=1)
    parser.add_argument('--checkpoints', nargs='*', default=[],
                        help='checkpoints of the previous stages, in order')
    parser.add_argument('--epochs', type=int, default=100000)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=200)
    parser.add_argument('--window-size', type=int, default=21)
    parser.add_argument('--skip', type=int, default=180,
                        help='drop the first snapshots (initial transient)')
    parser.add_argument('--out', default=None, help='where to save the checkpoint')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data = np.load(args.data)[args.key]
    scaled, _ = scale_channels(data)
    windowed = make_time_windows(scaled, window_size=args.window_size)
    windowed = windowed[args.skip:]

    stack = build_cae_stack(n_channels=data.shape[1])
    for model, path in zip(stack, args.checkpoints):
        model.load_state_dict(torch.load(path, map_location=device))

    # encode through the earlier stages to get the training data for this one
    x = torch.from_numpy(np.copy(windowed)).float()
    with torch.no_grad():
        for model in stack[:args.stage - 1]:
            model.to(device).eval()
            x = torch.cat([model.encode(x[i:i + args.batch_size].to(device)).cpu()
                           for i in range(0, len(x), args.batch_size)])

    train_loader, val_loader = make_loaders(x, batch_size=args.batch_size)

    model = stack[args.stage - 1].to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    checkpoint = args.out or 'cae_stage{}.pth'.format(args.stage)
    from src.training import train_autoencoder
    train_autoencoder(model, train_loader, val_loader, optimizer, epochs=args.epochs,
                      patience=args.patience, checkpoint_path=checkpoint, device=device)


if __name__ == '__main__':
    main()
