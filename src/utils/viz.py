"""
Pomoćne funkcije za vizualizaciju.
"""

import matplotlib.pyplot as plt
import numpy as np


def show_image_with_mask(image: np.ndarray, mask: np.ndarray, title: str = "", ax=None):
    """
    Iscrtava sliku sa preklopljenom maskom (brodovi crvenom bojom).

    Args:
        image: RGB slika, oblik (H, W, 3)
        mask: binarna maska, oblik (H, W)
        title: naslov
        ax: opcioni matplotlib axes (za mrežu slika)
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    ax.imshow(image)
    # Prikaži samo piksele broda, ostalo prozirno
    overlay = np.ma.masked_where(mask == 0, mask)
    ax.imshow(overlay, alpha=0.5, cmap="autumn")
    ax.set_title(title)
    ax.axis("off")
    return ax


def show_grid(images, masks, titles=None, cols: int = 3):
    """
    Prikazuje mrežu slika sa maskama.
    """
    n = len(images)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = np.array(axes).reshape(-1)

    for i in range(len(axes)):
        if i < n:
            t = titles[i] if titles else ""
            show_image_with_mask(images[i], masks[i], title=t, ax=axes[i])
        else:
            axes[i].axis("off")

    plt.tight_layout()
    return fig
