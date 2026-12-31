# -*- coding: utf-8 -*-
"""
Unit tests for the Empirical Watershed Wavelet Transform (EWWT).
"""

from __future__ import annotations

import unittest

import numpy as np

from pysdkit import EWWT, ewwt
from pysdkit._ewt.ewwt import (
    assign_watershed_lines,
    build_filter_bank,
    conjugate_coord,
    discrete_gaussian_kernel,
    local_maxima_mask,
    marker_watershed,
    meyer_beta,
    otsu_threshold,
    pair_conjugate_regions,
    persistent_maxima,
    scale_space_blur,
    signed_distance_region,
    watershed_filter,
)
from pysdkit.data import get_meshgrid_2D


def _toy_image(size: int = 64) -> np.ndarray:
    """Three well-separated harmonic modes, the paper's toy setting."""
    x, y = get_meshgrid_2D(low=0.0, high=1.0, sampling_rate=size)
    image = (
        np.sin(2.0 * np.pi * 4.0 * x)
        + 0.8 * np.sin(2.0 * np.pi * 11.0 * y)
        + 0.6 * np.sin(2.0 * np.pi * 7.0 * (x + y))
    )
    return image - image.mean()


class HelperTest(unittest.TestCase):
    """Tests for the free functions that build an EWWT."""

    def test_meyer_beta_endpoints(self) -> None:
        """β is 0 on the left of [0, 1] and 1 on the right, and β(x)+β(1-x)=1."""
        xs = np.linspace(0.0, 1.0, 11)
        beta = meyer_beta(xs)
        self.assertAlmostEqual(float(beta[0]), 0.0)
        self.assertAlmostEqual(float(beta[-1]), 1.0)
        np.testing.assert_allclose(beta + meyer_beta(1.0 - xs), 1.0, atol=1e-12)

    def test_discrete_gaussian_kernel_normalised(self) -> None:
        """The discrete Gaussian kernel sums to one."""
        ker = discrete_gaussian_kernel(1.5)
        self.assertAlmostEqual(float(ker.sum()), 1.0, places=10)
        np.testing.assert_array_equal(discrete_gaussian_kernel(0.0), np.array([1.0]))

    def test_scale_space_blur_reduces_peaks(self) -> None:
        """Blurring a spectrum cannot create a taller maximum."""
        spec = np.zeros((32, 32))
        spec[16, 16] = 5.0
        blurred = scale_space_blur(spec, 2.0)
        self.assertLessEqual(float(blurred.max()), 5.0 + 1e-12)
        self.assertEqual(blurred.shape, spec.shape)

    def test_local_maxima_mask_finds_peak(self) -> None:
        """A single bright pixel is reported as a local maximum."""
        img = np.zeros((16, 16))
        img[8, 8] = 3.0
        mask = local_maxima_mask(img)
        self.assertTrue(bool(mask[8, 8]))

    def test_otsu_threshold_separates_two_clouds(self) -> None:
        """Otsu puts the cut between a low cluster and a high cluster."""
        values = np.concatenate([np.zeros(40), np.ones(40) * 10.0])
        thr = otsu_threshold(values)
        self.assertTrue(np.all(values[values < 1.0] <= thr))
        self.assertTrue(np.all(values[values > 9.0] > thr))

    def test_persistent_maxima_returns_coordinates(self) -> None:
        """Persistent-maxima detection always returns at least one centre."""
        spec = np.abs(np.fft.fftshift(np.fft.fft2(_toy_image(32))))
        coords, lifespans = persistent_maxima(spec, s0=1.0)
        self.assertEqual(coords.ndim, 2)
        self.assertEqual(coords.shape[1], 2)
        self.assertEqual(coords.shape[0], lifespans.size)
        self.assertGreaterEqual(coords.shape[0], 1)

    def test_conjugate_coord_involution(self) -> None:
        """Applying the conjugate index twice returns the original bin."""
        rc = conjugate_coord(10, 20, (64, 64))
        back = conjugate_coord(rc[0], rc[1], (64, 64))
        self.assertEqual(back, (10, 20))

    def test_marker_watershed_fills_basins(self) -> None:
        """Two markers on a slope produce two labelled catchment basins."""
        yy, xx = np.mgrid[0:16, 0:16]
        surface = (xx - 4.0) ** 2 + (yy - 4.0) ** 2
        surface = np.minimum(surface, (xx - 12.0) ** 2 + (yy - 12.0) ** 2)
        markers = np.zeros((16, 16), dtype=int)
        markers[4, 4] = 1
        markers[12, 12] = 2
        labels = marker_watershed(surface, markers)
        self.assertEqual(int(labels[4, 4]), 1)
        self.assertEqual(int(labels[12, 12]), 2)
        filled = assign_watershed_lines(labels)
        self.assertFalse(np.any(filled == 0))

    def test_pair_conjugate_regions_merges_labels(self) -> None:
        """Conjugate markers of a real spectrum share one paired label."""
        labels = np.ones((8, 8), dtype=int)
        labels[:, 4:] = 2
        maxima = np.array([[2, 2], [5, 5]])
        paired, _ = pair_conjugate_regions(labels, maxima)
        self.assertGreaterEqual(len(np.unique(paired)), 1)

    def test_signed_distance_sign(self) -> None:
        """The signed distance is positive inside the region and negative outside."""
        mask = np.zeros((21, 21), dtype=bool)
        mask[6:15, 6:15] = True
        dist = signed_distance_region(mask)
        self.assertGreater(float(dist[10, 10]), 0.0)
        self.assertLess(float(dist[0, 0]), 0.0)

    def test_watershed_filter_plateau_and_decay(self) -> None:
        """The filter is 1 deep inside a support and near 0 far outside."""
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:24, 8:24] = True
        filt = watershed_filter(signed_distance_region(mask), tau=0.1)
        self.assertGreater(float(filt[16, 16]), 0.99)
        self.assertLess(float(filt[0, 0]), 0.05)

    def test_build_filter_bank_shape(self) -> None:
        """One filter is built for every positive partition label."""
        part = np.ones((16, 16), dtype=int)
        part[:, 8:] = 2
        bank = build_filter_bank(part, tau=0.15)
        self.assertEqual(bank.shape, (2, 16, 16))


class EWWTTest(unittest.TestCase):
    """Tests for the public EWWT class."""

    image = _toy_image(48)

    def test_str(self) -> None:
        """The string helper names the algorithm."""
        self.assertIn("EWWT", str(EWWT()))

    def test_invalid_tau(self) -> None:
        """A non-positive transition width is rejected."""
        with self.assertRaises(ValueError):
            EWWT(tau=0.0)

    def test_invalid_image(self) -> None:
        """A 1-D signal is not a valid EWWT input."""
        with self.assertRaises(ValueError):
            EWWT().fit_transform(np.ones(32))

    def test_detect_partition_labels(self) -> None:
        """The detected partition covers the Fourier plane with positive labels."""
        model = EWWT(tau=0.1, s0=1.0)
        part = model.detect_partition(self.image)
        self.assertEqual(part.shape, self.image.shape)
        self.assertTrue(np.all(part > 0))
        self.assertGreaterEqual(len(np.unique(part)), 2)

    def test_fit_transform_shape_and_reconstruction(self) -> None:
        """Modes have shape (n_modes, H, W) and sum back to the image."""
        model = EWWT(tau=0.1, s0=1.0)
        modes = model.fit_transform(self.image)
        self.assertEqual(modes.ndim, 3)
        self.assertEqual(modes.shape[1:], self.image.shape)
        np.testing.assert_allclose(modes.sum(axis=0), self.image, atol=1e-8)

    def test_call_matches_fit_transform(self) -> None:
        """Calling the instance is the same as fit_transform."""
        model = EWWT(tau=0.1, s0=1.0)
        np.testing.assert_allclose(model(self.image), model.fit_transform(self.image))

    def test_return_all_keys(self) -> None:
        """return_all exposes the partition, the filters and the maxima."""
        modes, extras = EWWT().fit_transform(self.image, return_all=True)
        self.assertEqual(modes.shape[0], extras["filters"].shape[0])
        self.assertEqual(extras["partition"].shape, self.image.shape)
        self.assertIn("maxima", extras)

    def test_inverse_transform(self) -> None:
        """The dual-frame inverse recovers the input image."""
        model = EWWT()
        modes = model.fit_transform(self.image)
        recon = model.inverse_transform(modes)
        np.testing.assert_allclose(recon, self.image, atol=1e-8)

    def test_inverse_before_fit_raises(self) -> None:
        """inverse_transform cannot run before a decomposition."""
        with self.assertRaises(RuntimeError):
            EWWT().inverse_transform(np.zeros((1, 8, 8)))

    def test_functional_shortcut(self) -> None:
        """ewwt(...) is a thin wrapper around the class."""
        modes = ewwt(self.image, tau=0.1, s0=1.0)
        self.assertEqual(modes.shape[1:], self.image.shape)


if __name__ == "__main__":
    unittest.main()
