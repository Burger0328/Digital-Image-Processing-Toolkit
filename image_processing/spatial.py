"""Intensity transformations and spatial-domain filters."""

import numpy as np


def piecewise_linear_transform(image, input_levels, output_levels):
    """Map intensities through a piecewise-linear transfer function."""
    x = np.asarray(input_levels, dtype=float)
    y = np.asarray(output_levels, dtype=float)
    if x.ndim != 1 or x.size < 2 or x.shape != y.shape or np.any(np.diff(x) <= 0):
        raise ValueError("levels must be equal-length, strictly increasing 1-D arrays")
    return np.clip(np.interp(image, x, y), 0, 255).astype(np.uint8)


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Equalize an 8-bit grayscale image using its cumulative histogram."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("expected a uint8 grayscale image")
    histogram = np.bincount(image.ravel(), minlength=256)
    nonzero = np.flatnonzero(histogram)
    if nonzero.size <= 1:
        return image.copy()
    cdf = histogram.cumsum()
    cdf_min = cdf[nonzero[0]]
    scale = (cdf - cdf_min) / (image.size - cdf_min)
    lookup = np.clip(np.round(255 * scale), 0, 255).astype(np.uint8)
    return lookup[image]


def _correlate3(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    padded = np.pad(image.astype(float), 1, mode="edge")
    output = np.zeros(image.shape, dtype=float)
    for row in range(image.shape[0]):
        for column in range(image.shape[1]):
            output[row, column] = np.sum(padded[row : row + 3, column : column + 3] * kernel)
    return output


def sharpen(image: np.ndarray) -> np.ndarray:
    """Sharpen a grayscale image by subtracting its discrete Laplacian."""
    laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
    return np.clip(image.astype(float) - _correlate3(image, laplacian), 0, 255).astype(np.uint8)


def gradient_magnitude(image: np.ndarray) -> np.ndarray:
    """Return a normalized uint8 Sobel gradient-magnitude image."""
    horizontal = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    vertical = horizontal.T
    gx, gy = _correlate3(image, horizontal), _correlate3(image, vertical)
    magnitude = np.hypot(gx, gy)
    maximum = magnitude.max()
    if maximum == 0:
        return np.zeros_like(image, dtype=np.uint8)
    return np.round(255 * magnitude / maximum).astype(np.uint8)

