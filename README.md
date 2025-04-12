# Flow Field Forecasting

Deep learning pipeline for predicting 2D snapshots of a physical fluid
system from previous timesteps, and upsampling them to a fine grid.

Started as a single Colab notebook (still in `notebooks/`), now being
refactored into a proper package.

## How it works

1. Three stacked 3D convolutional autoencoders compress windows of 21
   snapshots (7 variables, 8x32 grid) into a small latent space (21x7).
2. A transformer learns the dynamics of the latent space and predicts the
   next state from a window of past states, autoregressively.
3. A super resolution CNN maps the decoded coarse snapshots (8x32) back
   to the fine grid (64x256).

## Structure

- `src/` - the package (preprocessing, models, training, metrics, plots)
- `scripts/` - command line entry points for training
- `notebooks/` - the original notebook
- `data/` - place the simulation data here (see data/README.md)

## Usage

```
pip install -r requirements.txt
python scripts/train_cae.py --stage 1
python scripts/train_transformer.py --latent data/latent_space.npz
```
