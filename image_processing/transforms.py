"""Geometric image transformations and interpolation."""

import numpy as np


def rotation_matrix(height: int, width: int, angle: float) -> np.ndarray:
    """Return a homogeneous matrix that rotates around the image center."""
    cx, cy = (width - 1) / 2, (height - 1) / 2
    translate = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=float)
    cosine, sine = np.cos(angle), np.sin(angle)
    rotate = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    restore = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=float)
    return restore @ rotate @ translate


def _validate_grayscale(image: np.ndarray) -> None:
    if image.ndim != 2:
        raise ValueError("expected a two-dimensional grayscale image")


def rotate_nearest(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Rotate a grayscale image using inverse mapping and nearest neighbors."""
    _validate_grayscale(image)
    height, width = image.shape
    output = np.zeros_like(image)
    inverse = np.linalg.inv(matrix)

    for row_out in range(height):
        for column_out in range(width):
            column, row, _ = inverse @ np.array([column_out, row_out, 1.0])
            source_row, source_column = int(round(row)), int(round(column))
            if 0 <= source_row < height and 0 <= source_column < width:
                output[row_out, column_out] = image[source_row, source_column]
    return output


def rotate_bilinear(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Rotate a grayscale image using inverse mapping and bilinear interpolation."""
    _validate_grayscale(image)
    height, width = image.shape
    output = np.zeros_like(image)
    inverse = np.linalg.inv(matrix)

    for row_out in range(height):
        for column_out in range(width):
            column, row, _ = inverse @ np.array([column_out, row_out, 1.0])
            row0, column0 = int(np.floor(row)), int(np.floor(column))
            row1, column1 = row0 + 1, column0 + 1
            if not (0 <= row0 < height and row1 < height and 0 <= column0 < width and column1 < width):
                continue
            dr, dc = row - row0, column - column0
            value = (
                (1 - dr) * (1 - dc) * image[row0, column0]
                + dr * (1 - dc) * image[row1, column0]
                + (1 - dr) * dc * image[row0, column1]
                + dr * dc * image[row1, column1]
            )
            output[row_out, column_out] = np.clip(value, 0, 255)
    return output

