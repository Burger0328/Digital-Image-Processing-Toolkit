"""Generate a compact visual tour of the toolkit."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from image_processing import (
    gaussian_lowpass,
    gradient_magnitude,
    histogram_equalization,
    lossy_dct,
    region_segmentation,
)


def main():
    grayscale = data.camera()
    low_contrast = np.clip(grayscale / 2 + 60, 0, 255).astype(np.uint8)
    equalized = histogram_equalization(low_contrast)
    blurred = gaussian_lowpass(grayscale, variance=700)
    edges = gradient_magnitude(grayscale)
    compressed = lossy_dct(grayscale, discard_fraction=0.90)
    color = data.astronaut()
    segmented, iterations = region_segmentation(color, 6, seed=7)

    images = [low_contrast, equalized, blurred, edges, compressed, segmented]
    titles = [
        "Low contrast",
        "Histogram equalization",
        "Gaussian low-pass",
        "Sobel magnitude",
        "90% DCT coefficients removed",
        f"K-means segmentation ({iterations} iterations)",
    ]
    figure, axes = plt.subplots(2, 3, figsize=(12, 8))
    for axis, image, title in zip(axes.flat, images, titles):
        axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    output = Path(__file__).resolve().parents[1] / "results" / "demo.png"
    output.parent.mkdir(exist_ok=True)
    figure.savefig(output, dpi=150)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
