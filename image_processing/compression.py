"""DCT- and wavelet-based image processing."""

import numpy as np
import pywt


def dct_matrix(size: int) -> np.ndarray:
    """Construct an orthonormal DCT-II transformation matrix."""
    if size < 1:
        raise ValueError("size must be positive")
    positions = np.arange(size)
    frequencies = np.arange(size)[:, None]
    scale = np.full((size, 1), np.sqrt(2 / size))
    scale[0] = np.sqrt(1 / size)
    return scale * np.cos((2 * positions + 1) * frequencies * np.pi / (2 * size))


def dct_basis_images(size: int) -> np.ndarray:
    """Return all two-dimensional DCT basis images."""
    transform = dct_matrix(size)
    return np.einsum("ui,vj->uvij", transform, transform)


def lossy_dct(image: np.ndarray, block_size=8, discard_fraction=0.75) -> np.ndarray:
    """Discard the smallest-magnitude DCT coefficients in each image block."""
    if not 0 <= discard_fraction < 1:
        raise ValueError("discard_fraction must be in [0, 1)")
    if image.ndim != 2 or image.shape[0] % block_size or image.shape[1] % block_size:
        raise ValueError("image dimensions must be divisible by block_size")
    transform = dct_matrix(block_size)
    output = np.zeros(image.shape, dtype=float)
    discard = int(discard_fraction * block_size * block_size)
    for row in range(0, image.shape[0], block_size):
        for column in range(0, image.shape[1], block_size):
            block = image[row : row + block_size, column : column + block_size]
            coefficients = transform @ block @ transform.T
            if discard:
                indices = np.argpartition(np.abs(coefficients).ravel(), discard - 1)[:discard]
                coefficients.ravel()[indices] = 0
            output[row : row + block_size, column : column + block_size] = transform.T @ coefficients @ transform
    return np.clip(output, 0, 255).astype(np.uint8)


def lossy_wavelet(image, wavelet="haar", discard_fraction=0.75, level=2):
    """Discard small detail coefficients from a multilevel wavelet transform."""
    if not 0 <= discard_fraction < 1:
        raise ValueError("discard_fraction must be in [0, 1)")
    coefficients = pywt.wavedec2(image, wavelet, level=level)
    processed = [coefficients[0]]
    for detail_group in coefficients[1:]:
        group = []
        for detail in detail_group:
            result = detail.copy()
            discard = int(discard_fraction * result.size)
            if discard:
                indices = np.argpartition(np.abs(result).ravel(), discard - 1)[:discard]
                result.ravel()[indices] = 0
            group.append(result)
        processed.append(tuple(group))
    restored = pywt.waverec2(processed, wavelet)
    return np.clip(restored[: image.shape[0], : image.shape[1]], 0, 255).astype(np.uint8)

