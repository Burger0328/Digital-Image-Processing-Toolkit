import numpy as np

from image_processing.compression import dct_matrix, lossy_dct
from image_processing.frequency import dft2d, dft_roundtrip, subsample
from image_processing.morphology import connected_components, region_segmentation
from image_processing.restoration import hsi_to_rgb, rgb_to_hsi
from image_processing.spatial import gradient_magnitude, histogram_equalization
from image_processing.transforms import rotation_matrix, rotate_nearest


def test_dft_matches_numpy_and_roundtrips():
    image = np.arange(16, dtype=float).reshape(4, 4)
    assert np.allclose(dft2d(image), np.fft.fft2(image))
    rebuilt, _, _ = dft_roundtrip(image)
    assert np.allclose(rebuilt, image)


def test_dct_is_orthonormal_and_zero_discard_is_lossless():
    transform = dct_matrix(8)
    assert np.allclose(transform @ transform.T, np.eye(8))
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    assert np.max(np.abs(lossy_dct(image, discard_fraction=0).astype(int) - image)) <= 1


def test_identity_rotation_and_subsampling():
    image = np.arange(25, dtype=np.uint8).reshape(5, 5)
    matrix = rotation_matrix(*image.shape, 0)
    assert np.array_equal(rotate_nearest(image, matrix), image)
    assert np.array_equal(subsample(image, 2), image[::2, ::2])


def test_histogram_and_flat_gradient_edge_cases():
    flat = np.full((8, 8), 42, dtype=np.uint8)
    assert np.array_equal(histogram_equalization(flat), flat)
    assert not gradient_magnitude(flat).any()


def test_connected_components_reports_sizes():
    image = np.zeros((8, 8), dtype=np.uint8)
    image[1:3, 1:3] = 1
    image[5:8, 6:8] = 1
    labels, count, sizes = connected_components(image)
    assert count == 2
    assert sorted(sizes.tolist()) == [4, 6]
    assert labels.max() == 2


def test_rgb_hsi_roundtrip_and_deterministic_segmentation():
    rgb = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [128, 128, 128]]], dtype=np.uint8)
    rebuilt = hsi_to_rgb(rgb_to_hsi(rgb))
    assert np.max(np.abs(rebuilt.astype(int) - rgb.astype(int))) <= 1
    first, first_iterations = region_segmentation(rgb, 2, seed=10)
    second, second_iterations = region_segmentation(rgb, 2, seed=10)
    assert np.allclose(first, second)
    assert first_iterations == second_iterations

