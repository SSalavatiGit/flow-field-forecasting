import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def comparison_animation(matrices, titles, output_filename, nt_step=2, fps=10,
                         vmin=0, vmax=1):
    """Stack a few (nt, h, w) matrices vertically and animate them over time."""
    nt = matrices[0].shape[0]
    n = len(matrices)

    fig, axs = plt.subplots(n, 1, figsize=(16, 6 * n))
    if n == 1:
        axs = [axs]

    imgs = []
    texts = []
    for ax, matrix, title in zip(axs, matrices, titles):
        img = ax.imshow(matrix[0], vmin=vmin, vmax=vmax, cmap='viridis', aspect='auto')
        ax.set_title(title)
        imgs.append(img)
        texts.append(ax.text(0.02, 0.95, '', transform=ax.transAxes, color='white'))

    cbar_ax = fig.add_axes([0.93, 0.1, 0.02, 0.8])
    fig.colorbar(imgs[0], cax=cbar_ax)
    plt.tight_layout(rect=[0, 0, 0.9, 1])

    def update(t):
        for img, text, matrix in zip(imgs, texts, matrices):
            img.set_data(matrix[t])
            text.set_text('Time: {}'.format(t))
        return imgs + texts

    ani = FuncAnimation(fig, update, frames=range(0, nt, nt_step), blit=True)
    ani.save(output_filename, writer='ffmpeg', fps=fps)
    plt.close(fig)
