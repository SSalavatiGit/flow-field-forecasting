# Flow Field Forecasting

Predicting 2D snapshots of a physical fluid system from previous timesteps
with deep learning, then upsampling them to a fine grid.

The data is 2000 time snapshots of 7 physical variables of a simulated
fluid system, on a coarse (8x32) and a fine (64x256) grid.

## How it works

1. **Compression** - three stacked 3D convolutional autoencoders compress
   windows of 21 coarse snapshots into a small latent space (21x7).
2. **Forecasting** - a transformer learns the dynamics of the latent space
   and predicts the next state from a window of past states. Applied
   autoregressively it can forecast hundreds of steps ahead.
3. **Super resolution** - a CNN maps the decoded coarse snapshots (8x32)
   back to the fine grid (64x256).

## Results

Prediction of an unseen snapshot: coarse decoder output, super resolved
prediction, and the ground truth on the fine grid.

![prediction example](docs/prediction_example.png)

Relative prediction error per variable stays mostly below ~15% over
almost 400 forecasted timesteps:

![prediction error](docs/prediction_error.png)

## Project layout

- `src/` - preprocessing, models, training, metrics, plotting
- `scripts/` - command line entry points for training
- `tests/` - pytest suite
- `notebooks/` - the original research notebook this grew out of
- `data/` - place the simulation data here (see `data/README.md`)

## Usage

```
pip install -r requirements.txt
pytest tests/

python scripts/train_cae.py --stage 1
python scripts/train_transformer.py --latent data/latent_space.npz
```

Or with docker:

```
docker build -t flow-field-forecasting .
docker run -v $(pwd)/data:/app/data flow-field-forecasting scripts/train_cae.py --stage 1
```
