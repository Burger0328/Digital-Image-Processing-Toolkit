"""Fourier-domain filtering and sampling."""

import numpy as np


def dft2d(array: np.ndarray) -> np.ndarray:
    """Compute a two-dimensional DFT directly for educational use."""
    height, width = array.shape
    rows = np.exp(-2j * np.pi * np.outer(np.arange(height), np.arange(height)) / height)
    columns = np.exp(-2j * np.pi * np.outer(np.arange(width), np.arange(width)) / width)
    return rows @ array @ columns


def dft_roundtrip(image: np.ndarray):
    """Return the reconstructed image, centered magnitude, and phase."""
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    magnitude, phase = np.abs(spectrum), np.angle(spectrum)
    rebuilt = magnitude * np.exp(1j * phase)
    reconstruction = np.real(np.fft.ifft2(np.fft.ifftshift(rebuilt)))
    return reconstruction, magnitude, phase


def filter_in_frequency_domain(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a linear filter through zero-padded Fourier multiplication."""
    height, width = image.shape
    kernel_height, kernel_width = kernel.shape
    shape = (height + kernel_height - 1, width + kernel_width - 1)
    filtered = np.fft.ifft2(np.fft.fft2(image, shape) * np.fft.fft2(kernel, shape)).real
    row, column = kernel_height // 2, kernel_width // 2
    return filtered[row : row + height, column : column + width]


def _distance_squared(shape):
    rows = np.arange(shape[0]) - shape[0] // 2
    columns = np.arange(shape[1]) - shape[1] // 2
    return rows[:, None] ** 2 + columns[None, :] ** 2


def ideal_lowpass(image: np.ndarray, radius: float) -> np.ndarray:
    """Apply a circular ideal low-pass filter."""
    if radius < 0:
        raise ValueError("radius must be non-negative")
    mask = _distance_squared(image.shape) <= radius**2
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    return np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real


def gaussian_lowpass(image: np.ndarray, variance: float) -> np.ndarray:
    """Apply a Gaussian low-pass filter in the frequency domain."""
    if variance <= 0:
        raise ValueError("variance must be positive")
    mask = np.exp(-_distance_squared(image.shape) / (2 * variance))
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    return np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real


def subsample(image: np.ndarray, factor: int, antialias: bool = False) -> np.ndarray:
    """Subsample by an integer factor, optionally with Gaussian prefiltering."""
    if factor < 1:
        raise ValueError("factor must be a positive integer")
    source = image
    if antialias and factor > 1:
        variance = (min(image.shape[:2]) / (2 * factor)) ** 2
        source = gaussian_lowpass(image, variance)
    return source[::factor, ::factor]

