import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_error_curves(err, time_sampling=20, ylim=5, title='Reconstruction Error'):
    """Plot the per-channel relative error over time. err is (nt, nch)."""
    nch = err.shape[1]
    steps = np.arange(len(err))[::time_sampling]
    colors = sns.color_palette('deep', n_colors=nch)

    for ch in range(nch):
        print('Error of channel_{}: {:.2f}'.format(ch, np.average(err[:, ch])))
        plt.plot(steps, err[::time_sampling, ch], label='Variable {}'.format(ch + 1),
                 color=colors[ch], linewidth=2)

    plt.xlabel('Time Steps')
    plt.ylabel('Error %')
    plt.title(title)
    plt.ylim(0.0, ylim)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.show()


def plot_reconstruction(actual, reconstructed, t, ch, tt=10):
    """Contour comparison of one snapshot vs its reconstruction."""
    cmap = plt.get_cmap('viridis', 10)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    c0 = axes[0].contourf(actual[t, ch, tt], cmap=cmap, vmin=0, vmax=1)
    axes[1].contourf(reconstructed[t, ch, tt], cmap=cmap, vmin=0, vmax=1)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0].set_title('Actual - Variable = {}; @t = {}'.format(ch, t))
    axes[1].set_title('Reconstructed - Variable = {}; @t = {}'.format(ch, t))

    fig.colorbar(c0, ax=axes.ravel().tolist(), orientation='vertical')
    plt.show()


def plot_sr_comparison(low_q, high_q, ground_truth, t, ch):
    """Coarse input vs super-resolved output vs ground truth, side by side."""
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(20, 15))

    ax0.imshow(low_q[t, ch])
    ax1.imshow(high_q[t, ch])
    ax2.imshow(ground_truth[t, ch])

    ax0.set_title('Low-Quality Image')
    ax1.set_title('High-Quality Prediction')
    ax2.set_title('Ground Truth')

    plt.show()
