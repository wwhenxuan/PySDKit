# -*- coding: utf-8 -*-
"""
Unit tests for Prox-EMD (Pustelnik, Borgnat and Flandrin, 2014).
"""

from __future__ import annotations

import unittest

import numpy as np

from pysdkit import ProxEMD, prox_emd
from pysdkit._emd.prox_emd import (
    extrema_indices,
    extrema_operator,
    gradient_operator,
    laplacian_operator,
    prox_split,
)


def _two_tone(n: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slow tone + fast tone, a case classical EMD already handles."""
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    slow = np.sin(2.0 * np.pi * 4.0 * t)
    fast = 0.55 * np.sin(2.0 * np.pi * 28.0 * t)
    return t, slow, fast


def _rectangle_plus_tone(n: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piecewise-constant trend plus a tone — the Prox-EMD showcase."""
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    trend = np.where((t > 0.25) & (t < 0.70), 1.0, 0.0)
    tone = 0.35 * np.sin(2.0 * np.pi * 18.0 * t)
    return t, trend, tone


class OperatorTest(unittest.TestCase):
    """Tests for the sparse operators used by Prox-EMD."""

    def test_gradient_shape_and_null_constant(self) -> None:
        """The first-difference operator annihilates a constant trend."""
        A = gradient_operator(32)
        self.assertEqual(A.shape, (31, 32))
        np.testing.assert_allclose(A @ np.ones(32), 0.0, atol=1e-12)

    def test_laplacian_shape_and_null_linear(self) -> None:
        """The Laplacian annihilates a linear ramp."""
        A = laplacian_operator(40)
        self.assertEqual(A.shape, (38, 40))
        ramp = np.linspace(-1.0, 1.0, 40)
        np.testing.assert_allclose(A @ ramp, 0.0, atol=1e-12)

    def test_extrema_indices_on_sine(self) -> None:
        """A 5 Hz sine on [0, 1) has ten interior turning points."""
        t = np.linspace(0.0, 1.0, 200, endpoint=False)
        idx = extrema_indices(np.sin(2.0 * np.pi * 5.0 * t))
        self.assertGreaterEqual(idx.size, 8)
        self.assertTrue(np.all(idx[1:] > idx[:-1]))

    def test_extrema_operator_small_on_pure_imf(self) -> None:
        """Paper Eq. (3.2) is nearly zero on a symmetric sinusoid."""
        t = np.linspace(0.0, 1.0, 256, endpoint=False)
        imf = np.sin(2.0 * np.pi * 12.0 * t)
        D = extrema_operator(imf, kind="d1")
        residual = D @ imf
        self.assertLess(float(np.sqrt(np.mean(residual**2))), 0.05)

    def test_extrema_operator_rejects_unknown_kind(self) -> None:
        """Unknown extrema stencils must raise."""
        with self.assertRaises(ValueError):
            extrema_operator(np.sin(np.linspace(0, 8, 64)), kind="d3")


class ProxSplitTest(unittest.TestCase):
    """Tests for one variational IMF / trend split."""

    def test_two_tone_split(self) -> None:
        """One stage should peel the fast tone off the slow carrier."""
        _, slow, fast = _two_tone()
        x = slow + fast
        A = laplacian_operator(x.size)
        D = extrema_operator(x)
        fluct, trend = prox_split(x, A, D, eps_a=0.08, eps_d=0.4, n_iter=2500)
        self.assertGreater(float(np.corrcoef(fluct, fast)[0, 1]), 0.95)
        self.assertGreater(float(np.corrcoef(trend, slow)[0, 1]), 0.95)


class ProxEMDTest(unittest.TestCase):
    """Tests for the public ProxEMD class."""

    def test_str(self) -> None:
        """The string helper names the algorithm."""
        self.assertIn("Prox-EMD", str(ProxEMD()))

    def test_invalid_K(self) -> None:
        """K = 1 cannot hold both an IMF and a trend."""
        with self.assertRaises(ValueError):
            ProxEMD(K=1)

    def test_short_signal_raises(self) -> None:
        """Very short records are rejected before the solver starts."""
        with self.assertRaises(ValueError):
            ProxEMD(K=2, max_iter=20).fit_transform(np.ones(4))

    def test_fit_transform_shape_and_reconstruction(self) -> None:
        """Rows are modes; their sum recovers the input."""
        _, slow, fast = _two_tone()
        x = slow + fast
        modes = ProxEMD(K=2, max_iter=2500, eps_a=0.08, eps_d=0.4).fit_transform(x)
        self.assertEqual(modes.shape, (2, x.size))
        np.testing.assert_allclose(modes.sum(axis=0), x, atol=1e-10)

    def test_call_matches_fit_transform(self) -> None:
        """Calling the instance is the same as fit_transform."""
        _, slow, fast = _two_tone(192)
        x = slow + fast
        model = ProxEMD(K=2, max_iter=1200, eps_a=0.08, eps_d=0.4)
        np.testing.assert_allclose(model(x), model.fit_transform(x))

    def test_get_imfs_and_trend(self) -> None:
        """After a fit I can read the IMF stack and the leftover trend."""
        _, slow, fast = _two_tone(192)
        model = ProxEMD(K=2, max_iter=1200, eps_a=0.08, eps_d=0.4)
        with self.assertRaises(RuntimeError):
            model.get_imfs_and_trend()
        modes = model.fit_transform(slow + fast)
        imfs, trend = model.get_imfs_and_trend()
        self.assertEqual(imfs.shape[0], 1)
        np.testing.assert_allclose(imfs[0] + trend, modes.sum(axis=0))

    def test_rectangle_trend_is_recovered(self) -> None:
        """L1 Laplacian trend keeps the flat top of a rectangular pedestal."""
        _, trend, tone = _rectangle_plus_tone()
        x = trend + tone
        modes = ProxEMD(
            K=2,
            max_iter=3000,
            eps_a=0.05,
            eps_d=0.5,
            reg_trend="l1",
            reg_fluct="l1",
        ).fit_transform(x)
        self.assertGreater(float(np.corrcoef(modes[0], tone)[0, 1]), 0.90)
        self.assertGreater(float(np.corrcoef(modes[1], trend)[0, 1]), 0.95)

    def test_functional_shortcut(self) -> None:
        """prox_emd(...) is a thin wrapper around the class."""
        _, slow, fast = _two_tone(160)
        modes = prox_emd(slow + fast, K=2, max_iter=800, eps_a=0.08, eps_d=0.4)
        self.assertEqual(modes.shape[0], 2)

    def test_stage_parameter_length_mismatch(self) -> None:
        """Per-stage lists must be length 1 or K-1."""
        _, slow, fast = _two_tone(128)
        with self.assertRaises(ValueError):
            ProxEMD(K=3, max_iter=[100, 100, 100]).fit_transform(slow + fast)


if __name__ == "__main__":
    unittest.main()
