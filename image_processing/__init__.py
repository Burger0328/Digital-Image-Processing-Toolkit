"""Educational image-processing algorithms implemented with NumPy."""

from .compression import dct_matrix, lossy_dct, lossy_wavelet
from .frequency import gaussian_lowpass, ideal_lowpass, subsample
from .morphology import connected_components, region_segmentation, separate_lines
from .restoration import adaptive_local_noise_reduction, inverse_filter
from .spatial import gradient_magnitude, histogram_equalization, sharpen
from .transforms import rotation_matrix, rotate_bilinear, rotate_nearest

__all__ = [
    "adaptive_local_noise_reduction",
    "connected_components",
    "dct_matrix",
    "gaussian_lowpass",
    "gradient_magnitude",
    "histogram_equalization",
    "ideal_lowpass",
    "inverse_filter",
    "lossy_dct",
    "lossy_wavelet",
    "region_segmentation",
    "rotation_matrix",
    "rotate_bilinear",
    "rotate_nearest",
    "separate_lines",
    "sharpen",
    "subsample",
]

