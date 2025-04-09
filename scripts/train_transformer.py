"""Train the transformer on the latent space produced by the CAE stack."""

import argparse
import sys

sys.path.insert(0, '.')

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from src.config import Config
from src.models import LatentTransformer
from src.prediction import split_windows
from src.training import train_transformer


def main():
    cfg = Config()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latent', default='data/latent_space.npz',
                        help='npz file with the encoded latent space (key: ls)')
    parser.add_argument('--epochs', type=int, default=cfg.transformer_epochs)
    parser.add_argument('--batch-size', type=int, default=cfg.transformer_batch_size)
    parser.add_argument('--lr', type=float, default=cfg.transformer_lr)
    parser.add_argument('--patience', type=int, default=cfg.transformer_patience)
    parser.add_argument('--test-size', type=float, default=cfg.test_size)
    parser.add_argument('--out', default='transformer.pth')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ls = np.load(args.latent)['ls']
    # (n, 1, window, 1, features) -> (n, window, features)
    ls = ls.reshape(ls.shape[0], ls.shape[2], ls.shape[4])

    X, y = split_windows(ls)
    X = torch.FloatTensor(X)
    y = torch.FloatTensor(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, shuffle=False)

    model = LatentTransformer(
        input_dim=ls.shape[2], output_dim=ls.shape[2], d_model=cfg.d_model,
        nhead=cfg.nhead, num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_transformer(model, X_train, y_train, X_test, y_test, optimizer,
                      epochs=args.epochs, batch_size=args.batch_size,
                      patience=args.patience, checkpoint_path=args.out, device=device)


if __name__ == '__main__':
    main()
