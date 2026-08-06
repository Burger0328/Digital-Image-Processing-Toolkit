"""Morphology, edge detection, and color segmentation."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve2d


def separate_lines(image: np.ndarray, length=25):
    """Extract vertical and horizontal lines with morphological opening."""
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, length))
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))
    return (
        cv2.morphologyEx(image, cv2.MORPH_OPEN, vertical),
        cv2.morphologyEx(image, cv2.MORPH_OPEN, horizontal),
    )


def connected_components(image: np.ndarray):
    """Label 8-connected foreground regions using conditional dilation."""
    foreground = (image > 0).astype(np.uint8)
    unlabeled = foreground.copy()
    labels = np.zeros(foreground.shape, dtype=np.int32)
    structure = np.ones((3, 3), dtype=np.uint8)
    sizes = []
    while np.any(unlabeled):
        row, column = np.argwhere(unlabeled)[0]
        component = np.zeros_like(foreground)
        component[row, column] = 1
        while True:
            expanded = cv2.dilate(component, structure, iterations=1) & foreground
            if np.array_equal(expanded, component):
                break
            component = expanded
        sizes.append(int(component.sum()))
        labels[component > 0] = len(sizes)
        unlabeled[component > 0] = 0
    return labels, len(sizes), np.asarray(sizes)


def edge_detection(image: np.ndarray, sigma=0.5):
    """Compute gradient magnitude, direction, and non-maximum suppression."""
    image = np.asarray(image, dtype=float)
    span = np.ptp(image)
    normalized = (image - image.min()) / span if span else np.zeros_like(image)
    smooth = gaussian_filter(normalized, sigma=sigma)
    dx = np.array([[0, 0, 0], [-0.5, 0, 0.5], [0, 0, 0]])
    dy = dx.T
    gx = convolve2d(smooth, dx, mode="same", boundary="symm")
    gy = convolve2d(smooth, dy, mode="same", boundary="symm")
    magnitude, angle = np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx))
    bins = np.floor((((angle + 360) % 360) + 22.5) / 45).astype(int) % 8
    suppressed = np.zeros_like(magnitude)
    neighbors = {0: ((0, -1), (0, 1)), 1: ((-1, 1), (1, -1)), 2: ((-1, 0), (1, 0)), 3: ((-1, -1), (1, 1))}
    for row in range(1, image.shape[0] - 1):
        for column in range(1, image.shape[1] - 1):
            first, second = neighbors[bins[row, column] % 4]
            center = magnitude[row, column]
            if center >= magnitude[row + first[0], column + first[1]] and center >= magnitude[row + second[0], column + second[1]]:
                suppressed[row, column] = center
    return magnitude, angle, suppressed


def region_segmentation(image, clusters, max_iterations=80, tolerance=0.01, seed=None):
    """Segment an RGB image with reproducible k-means clustering."""
    if clusters < 1:
        raise ValueError("clusters must be positive")
    pixels = np.asarray(image, dtype=float).reshape(-1, image.shape[-1]) / 255.0
    generator = np.random.default_rng(seed)
    means = pixels[generator.choice(len(pixels), size=clusters, replace=False)]
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        distances = np.linalg.norm(pixels[:, None] - means[None, :], axis=2)
        labels = np.argmin(distances, axis=1)
        updated = means.copy()
        for cluster in range(clusters):
            members = pixels[labels == cluster]
            if len(members):
                updated[cluster] = members.mean(axis=0)
        if np.linalg.norm(updated - means, axis=1).sum() < tolerance:
            means = updated
            break
        means = updated
    output = means[labels].reshape(image.shape)
    return output, iterations

