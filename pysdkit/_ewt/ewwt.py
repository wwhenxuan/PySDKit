# -*- coding: utf-8 -*-
"""
Empirical Watershed Wavelet Transform (EWWT).

Hurat, B., Alvarado, Z. and Gilles, J.
The Empirical Watershed Wavelet.
Journal of Imaging, 6(12):140, 2020.
https://doi.org/10.3390/jimaging6120140

Unlike Tensor / Littlewood-Paley / Curvelet EWT, EWWT partitions the 2-D
Fourier plane into *arbitrary* supports: persistent spectral maxima are
found by a scale-space analysis, then a marker-controlled watershed draws
the catchment basins.  Meyer-like transition filters on those supports
form a frame, and the dual frame reconstructs the image.
"""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.special import iv


ArrayLike = Union[np.ndarray, Sequence[Sequence[float]]]


def meyer_beta(x: np.ndarray) -> np.ndarray:
    """Vectorised Meyer auxiliary function ``β`` from paper Eq. (10)."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    mid = (x > 0.0) & (x < 1.0)
    xm = x[mid]
    out[mid] = xm**4 * (35.0 - 84.0 * xm + 70.0 * xm**2 - 20.0 * xm**3)
    out[x >= 1.0] = 1.0
    return out


def discrete_gaussian_kernel(scale: float, alpha: float = 1.0) -> np.ndarray:
    """
    1-D discrete Gaussian ``T(k; s) = exp(-α s) I_k(α s)`` (paper Eq. (4)).
    """
    scale = float(max(scale, 0.0))
    if scale <= 0.0:
        return np.array([1.0])
    radius = int(max(3, np.ceil(4.0 * np.sqrt(alpha * scale + 1e-12))))
    k = np.arange(-radius, radius + 1)
    ker = np.exp(-alpha * scale) * iv(np.abs(k), alpha * scale)
    total = float(ker.sum())
    if total <= 0.0:
        return np.array([1.0])
    return ker / total


def scale_space_blur(spectrum: np.ndarray, scale: float) -> np.ndarray:
    """Separable 2-D discrete Gaussian blur of a magnitude spectrum."""
    if scale <= 0.0:
        return np.asarray(spectrum, dtype=float)
    ker = discrete_gaussian_kernel(scale)
    tmp = np.apply_along_axis(lambda m: np.convolve(m, ker, mode="same"), 1, spectrum)
    return np.apply_along_axis(lambda m: np.convolve(m, ker, mode="same"), 0, tmp)


def local_maxima_mask(image: np.ndarray) -> np.ndarray:
    """Boolean mask of 8-connected local maxima."""
    img = np.asarray(image, dtype=float)
    peak = img >= maximum_filter(img, size=3, mode="nearest")
    # Drop the global floor so a flat background is not a sea of maxima.
    peak &= img > np.percentile(img, 50.0)
    return peak


def otsu_threshold(values: np.ndarray, n_bins: int = 64) -> float:
    """Otsu threshold on a 1-D sample (used on maxima lifespans)."""
    v = np.asarray(values, dtype=float).ravel()
    if v.size == 0:
        return 0.0
    if np.allclose(v, v[0]):
        return float(v[0])
    hist, edges = np.histogram(v, bins=n_bins)
    hist = hist.astype(float)
    total = float(hist.sum())
    if total <= 0.0:
        return float(np.median(v))
    prob = hist / total
    omega = np.cumsum(prob)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mu = np.cumsum(prob * centers)
    mu_t = float(mu[-1])
    denom = np.maximum(omega * (1.0 - omega), 1e-16)
    sigma = (mu_t * omega - mu) ** 2 / denom
    idx = int(np.argmax(sigma))
    return float(centers[idx])


def persistent_maxima(
    spectrum: np.ndarray,
    s0: float = 1.0,
    kernel_size: int = 5,
    edge_exclude: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scale-space detection of persistent spectral maxima (paper §3.2.1).

    :return: ``(coords, lifespans)`` with ``coords`` of shape ``(n, 2)``
    """
    spec = np.asarray(spectrum, dtype=float)
    h, w = spec.shape
    s0 = float(s0)
    s_max = 4.0 * s0 * max(h, w) / float(max(kernel_size, 1))
    scales = np.arange(0.0, s_max + 0.5 * s0, s0)

    seed_mask = local_maxima_mask(spec)
    coords = np.column_stack(np.nonzero(seed_mask))
    if coords.size == 0:
        # Fall back to the global peak so the partition is never empty.
        peak = np.unravel_index(int(np.argmax(spec)), spec.shape)
        coords = np.array([[peak[0], peak[1]]], dtype=int)

    lifespans = np.zeros(coords.shape[0], dtype=float)
    alive = np.ones(coords.shape[0], dtype=bool)
    for s in scales[1:]:
        blurred = scale_space_blur(spec, float(s))
        peaks = local_maxima_mask(blurred)
        for i, (r, c) in enumerate(coords):
            if not alive[i]:
                continue
            r0, r1 = max(0, r - 1), min(h, r + 2)
            c0, c1 = max(0, c - 1), min(w, c + 2)
            if np.any(peaks[r0:r1, c0:c1]):
                lifespans[i] = float(s)
            else:
                alive[i] = False

    thresh = otsu_threshold(lifespans)
    keep = lifespans >= thresh
    if not np.any(keep):
        keep[np.argmax(lifespans)] = True

    kept = coords[keep]
    kept_life = lifespans[keep]
    if edge_exclude > 0:
        band = int(edge_exclude)
        inside = (
            (kept[:, 0] >= band)
            & (kept[:, 0] < h - band)
            & (kept[:, 1] >= band)
            & (kept[:, 1] < w - band)
        )
        if np.any(inside):
            kept, kept_life = kept[inside], kept_life[inside]
    return kept.astype(int), kept_life


def conjugate_coord(row: int, col: int, shape: Tuple[int, int]) -> Tuple[int, int]:
    """Conjugate frequency index on an ``fftshift``-ed grid."""
    h, w = shape
    r0, c0 = h // 2, w // 2
    ur = (row - r0) % h
    uc = (col - c0) % w
    cr = ((-ur) % h + r0) % h
    cc = ((-uc) % w + c0) % w
    return int(cr), int(cc)


def marker_watershed(surface: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """
    Marker-controlled watershed (Meyer).  ``surface`` is a topographic map;
    flooding starts at labelled ``markers`` and writes catchment labels.
    Watershed-line pixels stay 0 and are assigned afterwards.
    """
    height, width = surface.shape
    labels = np.zeros((height, width), dtype=int)
    labels[markers > 0] = markers[markers > 0]
    heap: List[Tuple[float, int, int, int]] = []
    for r, c in zip(*np.nonzero(markers)):
        heapq.heappush(heap, (float(surface[r, c]), int(markers[r, c]), int(r), int(c)))

    neigh = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while heap:
        _, lab, r, c = heapq.heappop(heap)
        for dr, dc in neigh:
            rr, cc = r + dr, c + dc
            if rr < 0 or cc < 0 or rr >= height or cc >= width:
                continue
            if labels[rr, cc] != 0:
                continue
            labels[rr, cc] = lab
            heapq.heappush(heap, (float(surface[rr, cc]), lab, rr, cc))
    return labels


def assign_watershed_lines(labels: np.ndarray) -> np.ndarray:
    """Give leftover 0-pixels the label of a neighbouring basin."""
    out = labels.copy()
    h, w = out.shape
    zeros = np.argwhere(out == 0)
    for r, c in zeros:
        votes = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w and out[rr, cc] > 0:
                    votes.append(int(out[rr, cc]))
        if votes:
            out[r, c] = max(set(votes), key=votes.count)
        else:
            out[r, c] = 1
    return out


def pair_conjugate_regions(
    labels: np.ndarray, maxima: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Merge conjugate basins of a real-valued image (paper Algorithm 1).
    """
    paired = np.zeros_like(labels)
    used = set()
    next_id = 1
    maxima_list = [tuple(map(int, p)) for p in maxima]
    for r, c in maxima_list:
        lab = int(labels[r, c])
        if lab in used or lab <= 0:
            continue
        cr, cc = conjugate_coord(r, c, labels.shape)
        lab_c = int(labels[cr, cc])
        members = {lab}
        if lab_c > 0:
            members.add(lab_c)
        for m in members:
            paired[labels == m] = next_id
            used.add(m)
        next_id += 1
    # Any leftover basin (no surviving marker) stays as its own mode.
    leftover = np.unique(labels[paired == 0])
    for lab in leftover:
        if lab <= 0:
            continue
        paired[labels == lab] = next_id
        next_id += 1
    return paired, maxima


def signed_distance_region(mask: np.ndarray) -> np.ndarray:
    """
    Signed distance to the region boundary, scaled by ``2π / N`` (Eq. (6)).
    Positive inside the region, negative outside.
    """
    mask = np.asarray(mask, dtype=bool)
    n = float(max(mask.shape))
    inside = distance_transform_edt(mask)
    outside = distance_transform_edt(~mask)
    signed = np.where(mask, inside, -outside)
    return (2.0 * np.pi / n) * signed


def watershed_filter(distance: np.ndarray, tau: float) -> np.ndarray:
    """Arbitrary-support empirical wavelet of paper Eq. (8)."""
    tau = float(tau)
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    filt = np.zeros_like(distance, dtype=float)
    filt[distance > tau] = 1.0
    trans = np.abs(distance) <= tau
    filt[trans] = np.cos(
        0.5 * np.pi * meyer_beta((tau - distance[trans]) / (2.0 * tau))
    )
    return filt


def build_filter_bank(partition: np.ndarray, tau: float) -> np.ndarray:
    """Stack one EWWT filter per partition label. Shape ``(n_modes, H, W)``."""
    labels = np.unique(partition)
    labels = labels[labels > 0]
    filters = []
    for lab in labels:
        dist = signed_distance_region(partition == lab)
        filters.append(watershed_filter(dist, tau))
    if not filters:
        raise RuntimeError("empty Fourier partition")
    return np.stack(filters, axis=0)


class EWWT(object):
    """
    Empirical Watershed Wavelet Transform for 2-D images.

    Classical 2-D EWT detects rectangles, rings or polar wedges.  EWWT
    removes that shape constraint:

    1. build a scale-space of ``|FFT(f)|`` and keep persistent maxima;
    2. run a marker-controlled watershed on ``-|FFT(f)|``;
    3. pair conjugate basins when ``f`` is real;
    4. build Meyer-like filters on the arbitrary supports;
    5. inverse-FFT each filtered spectrum.

    **Reference**

    Hurat, B., Alvarado, Z. and Gilles, J.
    The Empirical Watershed Wavelet. *Journal of Imaging*, 6(12):140, 2020.

    :param tau: transition width of the empirical wavelet (paper default 0.1)
    :param s0: scale-space step (paper default 1.0; 0.1 for texture work)
    :param kernel_size: ``K`` in ``s_max = 4 s0 N / K``
    :param edge_exclude: drop maxima closer than this many pixels to the
                         Fourier-domain border (0 = keep all)
    :param pair_conjugates: merge ``±μ`` basins for real images
    """

    def __init__(
        self,
        tau: float = 0.1,
        s0: float = 1.0,
        kernel_size: int = 5,
        edge_exclude: int = 0,
        pair_conjugates: bool = True,
    ) -> None:
        if tau <= 0.0:
            raise ValueError("tau must be positive")
        if s0 <= 0.0:
            raise ValueError("s0 must be positive")
        self.tau = float(tau)
        self.s0 = float(s0)
        self.kernel_size = int(kernel_size)
        self.edge_exclude = int(edge_exclude)
        self.pair_conjugates = bool(pair_conjugates)
        self.partition_: Optional[np.ndarray] = None
        self.unpaired_partition_: Optional[np.ndarray] = None
        self.filters_: Optional[np.ndarray] = None
        self.maxima_: Optional[np.ndarray] = None
        self._spectrum_shape: Optional[Tuple[int, int]] = None

    def __call__(
        self, image: ArrayLike, return_all: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
        """Allow ``EWWT(...)(image)`` as a shortcut for ``fit_transform``."""
        return self.fit_transform(image, return_all=return_all)

    def __str__(self) -> str:
        return "Empirical Watershed Wavelet Transform (EWWT)"

    def _check_image(self, image: ArrayLike) -> np.ndarray:
        img = np.asarray(image, dtype=float)
        if img.ndim != 2:
            raise ValueError("EWWT expects a 2-D image of shape (H, W)")
        if min(img.shape) < 8:
            raise ValueError("image sides must be at least 8 pixels")
        if not np.all(np.isfinite(img)):
            raise ValueError("image contains NaN or Inf")
        return img

    def detect_partition(self, image: ArrayLike) -> np.ndarray:
        """
        Detect the Fourier partition ``{Ω_n}`` of an image.

        :return: integer label map in fftshifted frequency coordinates
        """
        img = self._check_image(image)
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(img)))
        maxima, _ = persistent_maxima(
            spectrum,
            s0=self.s0,
            kernel_size=self.kernel_size,
            edge_exclude=self.edge_exclude,
        )
        markers = np.zeros(spectrum.shape, dtype=int)
        for i, (r, c) in enumerate(maxima, start=1):
            markers[int(r), int(c)] = i
        # Invert so watershed follows valleys of |F|, i.e. ridges of -|F|.
        labels = marker_watershed(-spectrum, markers)
        labels = assign_watershed_lines(labels)
        self.unpaired_partition_ = labels.copy()
        if self.pair_conjugates:
            labels, maxima = pair_conjugate_regions(labels, maxima)
        self.partition_ = labels
        self.maxima_ = maxima
        self._spectrum_shape = spectrum.shape
        return labels

    def fit_transform(
        self, image: ArrayLike, return_all: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
        """
        Decompose an image with the empirical watershed wavelet transform.

        :param image: real 2-D array ``(H, W)``
        :param return_all: if True, also return partition, filters and maxima
        :return: modes of shape ``(n_modes, H, W)``
        """
        img = self._check_image(image)
        partition = self.detect_partition(img)
        filters = build_filter_bank(partition, self.tau)
        self.filters_ = filters

        spectrum = np.fft.fftshift(np.fft.fft2(img))
        modes = np.empty((filters.shape[0],) + img.shape, dtype=float)
        self._complex_modes = np.empty((filters.shape[0],) + img.shape, dtype=complex)
        for i, filt in enumerate(filters):
            coeff = np.fft.ifft2(np.fft.ifftshift(spectrum * filt))
            self._complex_modes[i] = coeff
            modes[i] = np.real(coeff)

        if return_all:
            extras = {
                "partition": partition,
                "unpaired": self.unpaired_partition_,
                "filters": filters,
                "maxima": self.maxima_,
            }
            return modes, extras
        return modes

    def inverse_transform(self, modes: np.ndarray) -> np.ndarray:
        """
        Reconstruct an image from EWWT coefficients via the dual frame.

        :param modes: array ``(n_modes, H, W)`` from :meth:`fit_transform`
        """
        if self.filters_ is None:
            raise RuntimeError("call fit_transform before inverse_transform")
        modes = np.asarray(modes, dtype=float)
        if modes.shape != self.filters_.shape:
            raise ValueError("modes and stored filters must share the same shape")
        # Analysis filters overlap in the Meyer transitions and |φ_n|^2 sums
        # to one, but the returned modes are real.  Summing those real modes
        # recovers the image; the dual-frame formula is applied to the stored
        # complex coefficients when they are still available.
        if getattr(self, "_complex_modes", None) is not None and np.allclose(
            np.real(self._complex_modes), modes
        ):
            energy = np.maximum(np.sum(self.filters_**2, axis=0), 1e-16)
            recon_spec = np.zeros(self.filters_.shape[1:], dtype=complex)
            for coeff, filt in zip(self._complex_modes, self.filters_):
                recon_spec += np.fft.fftshift(np.fft.fft2(coeff)) * (filt / energy)
            return np.real(np.fft.ifft2(np.fft.ifftshift(recon_spec)))
        return modes.sum(axis=0)


def ewwt(
    image: ArrayLike,
    tau: float = 0.1,
    s0: float = 1.0,
    return_all: bool = False,
    **kwargs,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    """Functional shortcut around :class:`EWWT`."""
    return EWWT(tau=tau, s0=s0, **kwargs).fit_transform(image, return_all=return_all)
