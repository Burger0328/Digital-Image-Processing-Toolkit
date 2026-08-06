"""Noise reduction, inverse filtering, and color-space operations."""

import numpy as np
from skimage import exposure


def adaptive_local_noise_reduction(image, noise_variance, window_size=5):
    """Reduce additive noise using local mean and variance estimates."""
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if noise_variance < 0:
        raise ValueError("noise_variance must be non-negative")
    image = np.asarray(image, dtype=float)
    pad = window_size // 2
    padded = np.pad(image, pad, mode="reflect")
    output = np.zeros_like(image)
    for row in range(image.shape[0]):
        for column in range(image.shape[1]):
            window = padded[row : row + window_size, column : column + window_size]
            local_mean, local_variance = window.mean(), window.var()
            denominator = max(local_variance, noise_variance, np.finfo(float).eps)
            output[row, column] = image[row, column] - (
                noise_variance / denominator
            ) * (image[row, column] - local_mean)
    return output


def inverse_filter(degraded_image, kernel, threshold=0.01):
    """Restore an image with thresholded inverse filtering."""
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    transfer = np.fft.fft2(kernel, s=degraded_image.shape)
    degraded = np.fft.fft2(degraded_image)
    estimate = np.zeros_like(degraded, dtype=complex)
    stable = np.abs(transfer) >= threshold
    estimate[stable] = degraded[stable] / transfer[stable]
    return np.fft.ifft2(estimate).real


def rgb_to_hsi(rgb: np.ndarray) -> np.ndarray:
    """Convert an 8-bit RGB image to normalized HSI."""
    values = np.asarray(rgb, dtype=float) / 255.0
    red, green, blue = values[..., 0], values[..., 1], values[..., 2]
    numerator = 0.5 * ((red - green) + (red - blue))
    denominator = np.sqrt((red - green) ** 2 + (red - blue) * (green - blue))
    theta = np.arccos(np.clip(numerator / np.maximum(denominator, 1e-12), -1, 1))
    hue = np.where(blue <= green, theta, 2 * np.pi - theta) / (2 * np.pi)
    total = red + green + blue
    saturation = np.where(total > 1e-12, 1 - 3 * np.minimum.reduce([red, green, blue]) / total, 0)
    intensity = total / 3
    return np.stack((hue, saturation, intensity), axis=-1)


def hsi_to_rgb(hsi: np.ndarray) -> np.ndarray:
    """Convert normalized HSI values to an 8-bit RGB image."""
    hue = np.mod(hsi[..., 0], 1.0) * 2 * np.pi
    saturation, intensity = hsi[..., 1], hsi[..., 2]
    red = np.zeros_like(hue); green = np.zeros_like(hue); blue = np.zeros_like(hue)

    first = hue < 2 * np.pi / 3
    blue[first] = intensity[first] * (1 - saturation[first])
    red[first] = intensity[first] * (1 + saturation[first] * np.cos(hue[first]) / np.maximum(np.cos(np.pi / 3 - hue[first]), 1e-12))
    green[first] = 3 * intensity[first] - red[first] - blue[first]

    second = (hue >= 2 * np.pi / 3) & (hue < 4 * np.pi / 3)
    shifted = hue[second] - 2 * np.pi / 3
    red[second] = intensity[second] * (1 - saturation[second])
    green[second] = intensity[second] * (1 + saturation[second] * np.cos(shifted) / np.maximum(np.cos(np.pi / 3 - shifted), 1e-12))
    blue[second] = 3 * intensity[second] - red[second] - green[second]

    third = ~(first | second)
    shifted = hue[third] - 4 * np.pi / 3
    green[third] = intensity[third] * (1 - saturation[third])
    blue[third] = intensity[third] * (1 + saturation[third] * np.cos(shifted) / np.maximum(np.cos(np.pi / 3 - shifted), 1e-12))
    red[third] = 3 * intensity[third] - green[third] - blue[third]
    return np.clip(255 * np.stack((red, green, blue), axis=-1), 0, 255).astype(np.uint8)


def equalize_color_intensity(rgb: np.ndarray) -> np.ndarray:
    """Equalize only HSI intensity to preserve hue more faithfully."""
    hsi = rgb_to_hsi(rgb)
    hsi[..., 2] = exposure.equalize_hist(hsi[..., 2])
    return hsi_to_rgb(hsi)

