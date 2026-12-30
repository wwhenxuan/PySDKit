# -*- coding: utf-8 -*-
"""
Prox-EMD: Empirical Mode Decomposition revisited by multicomponent
non-smooth convex optimization.

Pustelnik, N., Borgnat, P. and Flandrin, P.
Empirical Mode Decomposition revisited by multicomponent non smooth
convex optimization.
Signal Processing, 102:313–331, 2014.
https://doi.org/10.1016/j.sigpro.2014.03.014

Conference precursor:
Pustelnik, N., Borgnat, P. and Flandrin, P.
A multicomponent proximal algorithm for Empirical Mode Decomposition.
EUSIPCO, Bucharest, 2012.

This module is a Python port of the authors' MATLAB toolbox ``prox_emd.m``
(CeCILL-B).  Classical sifting is replaced by a sequential variational
problem: at stage ``k`` I split the current residue into a smooth trend
``a`` and a fluctuation / IMF ``d``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from pysdkit._emd._find_extrema import find_extrema_simple
from pysdkit.utils import get_timeline


ArrayLike = Union[np.ndarray, Sequence[float]]


def _as_1d(signal: ArrayLike) -> np.ndarray:
    """Return a contiguous 1-D float64 view of ``signal``."""
    x = np.asarray(signal, dtype=float).ravel()
    if x.size < 8:
        raise ValueError("signal length must be at least 8 samples")
    if not np.all(np.isfinite(x)):
        raise ValueError("signal contains NaN or Inf")
    return x


def _norm_choice(name: str) -> str:
    key = str(name).lower().replace("ℓ", "l")
    if key not in ("l1", "l2"):
        raise ValueError("norm must be 'l1' or 'l2'")
    return key


def gradient_operator(n: int) -> sparse.csr_matrix:
    """
    First-order forward difference ``A`` of shape ``(n-1, n)``.

    ``(A x)[i] = x[i+1] - x[i]``.  Used when ``filt='gradient'``.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    diag = np.ones(n - 1)
    return sparse.diags([-diag, diag], [0, 1], shape=(n - 1, n), format="csr")


def laplacian_operator(n: int) -> sparse.csr_matrix:
    """
    Second-order difference ``A`` of shape ``(n-2, n)``.

    ``(A x)[i] = x[i] - 2 x[i+1] + x[i+2]``.  Default trend operator
    in ``prox_emd.m`` (``filt='laplacian'``).
    """
    if n < 3:
        raise ValueError("n must be >= 3")
    ones = np.ones(n - 2)
    return sparse.diags(
        [ones, -2.0 * ones, ones], [0, 1, 2], shape=(n - 2, n), format="csr"
    )


def extrema_indices(signal: np.ndarray) -> np.ndarray:
    """
    Sorted interior extrema of a 1-D signal (0-based).

    I reuse the simple EMD extrema detector already in the package.
    """
    x = np.asarray(signal, dtype=float).ravel()
    time = get_timeline(x.size, dtype=float)
    max_pos, _, min_pos, _, _ = find_extrema_simple(time=time, signal=x)
    idx = np.unique(np.concatenate([max_pos, min_pos]).astype(int))
    idx = idx[(idx > 0) & (idx < x.size - 1)]
    return idx


def extrema_operator(signal: np.ndarray, kind: str = "d1") -> sparse.csr_matrix:
    """
    Extrema operator ``D_k`` from Pustelnik *et al.* (2014), Eq. (3.2)–(3.3).

    At each interior extremum ``t`` of the current residue I compare the
    sample with a linear interpolant of the neighbouring samples.  ``d1``
    uses the two adjacent samples; ``d2`` uses a second-order stencil.
    """
    x = np.asarray(signal, dtype=float).ravel()
    n = x.size
    kind = str(kind).lower()
    if kind not in ("d1", "d2"):
        raise ValueError("ext must be 'd1' or 'd2'")

    extrema = extrema_indices(x)
    if extrema.size < 3:
        # No oscillation left: a dummy zero row keeps the solver defined.
        return sparse.csr_matrix((1, n))

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    row = 0
    # Paper Eq. (3.2): compare d at extremum ℓ with the interpolant of the
    # neighbouring *extrema* ℓ-1 and ℓ+1 (the opposite envelope).
    for ell in range(1, extrema.size - 1):
        t_prev = int(extrema[ell - 1])
        t = int(extrema[ell])
        t_next = int(extrema[ell + 1])
        if kind == "d1":
            alpha = float(t_next - t)
            beta = float(t - t_prev)
            denom = alpha + beta
            rows.extend([row, row, row])
            cols.extend([t, t_prev, t_next])
            # Paper Eq. (3.2): d[t] + weighted neighbour extrema ≈ 0
            # (max + lower envelope, or min + upper envelope).
            data.extend([1.0, beta / denom, alpha / denom])
        else:
            # ``d2``: second difference on the extrema grid.
            alpha = float(t_next - t)
            beta = float(t - t_prev)
            rows.extend([row, row, row])
            cols.extend([t_prev, t, t_next])
            data.extend([1.0 / beta, -(1.0 / alpha + 1.0 / beta), 1.0 / alpha])
        row += 1

    if row == 0:
        return sparse.csr_matrix((1, n))
    return sparse.csr_matrix((data, (rows, cols)), shape=(row, n))


def _soft_threshold(x: np.ndarray, thresh: float) -> np.ndarray:
    """Proximity operator of ``thresh * ||.||_1``."""
    return np.sign(x) * np.maximum(np.abs(x) - thresh, 0.0)


def _prox_l2sq(x: np.ndarray, weight: float) -> np.ndarray:
    """Proximity operator of ``weight * ||.||_2^2``."""
    return x / (1.0 + 2.0 * weight)


def _spectral_norm(op: sparse.spmatrix, n_iter: int = 25) -> float:
    """Largest singular value of a sparse operator (power / eigsh)."""
    if op.shape[0] == 0 or op.shape[1] == 0 or op.nnz == 0:
        return 1.0
    try:
        gram = (op.T @ op).tocsc()
        val = eigsh(gram, k=1, which="LM", return_eigenvectors=False, maxiter=200)
        return float(np.sqrt(max(val[0], 0.0)))
    except Exception:
        rng = np.random.default_rng(0)
        v = rng.normal(size=op.shape[1])
        v /= np.linalg.norm(v) + 1e-16
        for _ in range(n_iter):
            v = op.T @ (op @ v)
            nrm = np.linalg.norm(v)
            if nrm < 1e-16:
                return 1.0
            v /= nrm
        return float(np.linalg.norm(op @ v))


def _prox_data_fidelity(
    a: np.ndarray, d: np.ndarray, x: np.ndarray, tau: float, data_fid: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Proximal step of the data term ``||x - a - d||``.

    For ``l2`` I use the squared Euclidean fidelity of the toolbox.
    For ``l1`` I shrink the residual ``x - a - d``.
    """
    if data_fid == "l2":
        # prox of (1/2)||x-a-d||^2 : both variables move by the same residual step
        s = (a + d + 2.0 * tau * x) / (1.0 + 2.0 * tau)
        step = tau * (x - s)
        return a + step, d + step

    residual = x - a - d
    # prox of ||x-a-d||_1 shrinks the residual; split the correction evenly
    shrink = np.sign(residual) * np.maximum(np.abs(residual) - tau, 0.0)
    delta = 0.5 * (residual - shrink)
    return a + delta, d + delta


def _prox_reg(y: np.ndarray, sigma: float, weight: float, norm: str) -> np.ndarray:
    """
    ``prox_{sigma f^*}`` for ``f = weight * ||.||_norm`` (``l2`` means squared).
    """
    if weight <= 0.0:
        return np.zeros_like(y)
    if norm == "l1":
        # f(u) = weight ||u||_1  =>  prox_{f/sigma}(v) = soft(v, weight/sigma)
        return y - sigma * _soft_threshold(y / sigma, weight / sigma)
    # f(u) = weight ||u||_2^2
    return y - sigma * _prox_l2sq(y / sigma, weight / sigma)


def prox_split(
    residue: np.ndarray,
    trend_op: sparse.csr_matrix,
    fluct_op: sparse.csr_matrix,
    eps_a: float,
    eps_d: float,
    n_iter: int,
    data_fid: str = "l2",
    reg_trend: str = "l2",
    reg_fluct: str = "l1",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    One Prox-EMD stage: split ``residue`` into ``(fluctuation, trend)``.

    I solve the regularized problem written in ``prox_emd.m``:

    .. math::

        \\min_{a,d}\\;
        \\|x-a-d\\|_p^{p}
        + c_1\\|A a\\|_q^{q}
        + c_2\\|D d\\|_r^{r}

    with a Chambolle–Pock primal–dual iteration (the same family as the
    M+SFBF solver analysed in the 2014 paper).
    """
    x = np.asarray(residue, dtype=float).ravel()
    a = np.zeros_like(x)
    d = x.copy()
    ya = np.zeros(trend_op.shape[0])
    yd = np.zeros(fluct_op.shape[0])

    lip = max(_spectral_norm(trend_op), _spectral_norm(fluct_op), 1.0)
    # Same step-size recipe as prox_emd.m: theta ~ ||K||, gamma ~ 1/theta.
    theta = max(np.sqrt(2.0), max(1.0, lip))
    eps = 0.90 / (theta + 1.0)
    gamma = (1.0 - eps) / theta
    tau = gamma
    sigma = gamma

    a_bar, d_bar = a.copy(), d.copy()
    for _ in range(int(n_iter)):
        a_old, d_old = a, d
        a, d = _prox_data_fidelity(
            a - tau * (trend_op.T @ ya),
            d - tau * (fluct_op.T @ yd),
            x,
            tau,
            data_fid,
        )
        a_bar = 2.0 * a - a_old
        d_bar = 2.0 * d - d_old
        ya = _prox_reg(ya + sigma * (trend_op @ a_bar), sigma, eps_a, reg_trend)
        yd = _prox_reg(yd + sigma * (fluct_op @ d_bar), sigma, eps_d, reg_fluct)

    return d, a


def _as_stage_list(value, n_stages: int, default):
    """Broadcast a scalar / sequence parameter to one value per stage."""
    if value is None:
        return [default] * n_stages
    if np.isscalar(value) or isinstance(value, str):
        return [value] * n_stages
    seq = list(value)
    if len(seq) == 1:
        return seq * n_stages
    if len(seq) != n_stages:
        raise ValueError(
            "parameter length must be 1 or K-1 (got {} for {} stages)".format(
                len(seq), n_stages
            )
        )
    return seq


class ProxEMD(object):
    """
    Proximal Empirical Mode Decomposition (Prox-EMD).

    Classical EMD extracts each IMF by sifting: spline envelopes, a local
    mean, and a heuristic stop.  Prox-EMD keeps the sequential IMF / trend
    split, but replaces sifting by a convex program.  At stage ``k`` I seek

    .. math::

        (a_k, d_k)
        =
        \\arg\\min_{a,d}
        \\|a_{k-1}-a-d\\|_p
        + c_1\\|A a\\|_q
        + c_2\\|D_k d\\|_r,

    where ``A`` penalises roughness of the trend and ``D_k`` encodes the
    zero-mean-envelope condition at the extrema of the current residue
    (paper Eq. (3.2)).  Because the problem is convex, the proximal solver
    has a convergence guarantee that sifting does not.

    **Reference**

    Pustelnik, N., Borgnat, P. and Flandrin, P.
    Empirical Mode Decomposition revisited by multicomponent non smooth
    convex optimization. *Signal Processing*, 102:313–331, 2014.

    MATLAB toolbox: ``prox_emd.m`` (Pustelnik, 2014, CeCILL-B).

    :param K: number of output components, including the final trend.
              ``None`` → run classical EMD and reuse its mode count.
    :param max_iter: proximal iterations per stage (scalar or length ``K-1``).
    :param eps_a: trend penalty ``c1`` (scalar or length ``K-1``).
                  ``None`` → calibrated from a classical EMD, as in MATLAB.
    :param eps_d: fluctuation penalty ``c2`` (scalar or length ``K-1``).
    :param data_fid: data-fidelity norm, ``'l2'`` (default) or ``'l1'``.
    :param reg_trend: trend regularizer, ``'l2'`` (default) or ``'l1'``.
    :param reg_fluct: fluctuation regularizer, ``'l1'`` (default) or ``'l2'``.
    :param filt: trend operator, ``'laplacian'`` (default) or ``'gradient'``.
    :param ext: extrema operator, ``'d1'`` (default) or ``'d2'``.
    """

    def __init__(
        self,
        K: Optional[int] = None,
        max_iter: Union[int, Sequence[int]] = 3000,
        eps_a: Optional[Union[float, Sequence[float]]] = None,
        eps_d: Optional[Union[float, Sequence[float]]] = None,
        data_fid: Union[str, Sequence[str]] = "l2",
        reg_trend: Union[str, Sequence[str]] = "l2",
        reg_fluct: Union[str, Sequence[str]] = "l1",
        filt: Union[str, Sequence[str]] = "laplacian",
        ext: Union[str, Sequence[str]] = "d1",
    ) -> None:
        if K is not None and int(K) < 2:
            raise ValueError("K must be at least 2 (one IMF + trend)")
        self.K = None if K is None else int(K)
        self.max_iter = max_iter
        self.eps_a = eps_a
        self.eps_d = eps_d
        self.data_fid = data_fid
        self.reg_trend = reg_trend
        self.reg_fluct = reg_fluct
        self.filt = filt
        self.ext = ext
        self.imfs: Optional[np.ndarray] = None
        self.residue: Optional[np.ndarray] = None

    def __call__(self, signal: ArrayLike, K: Optional[int] = None) -> np.ndarray:
        """Allow ``ProxEMD(...)(signal)`` as a shortcut for ``fit_transform``."""
        return self.fit_transform(signal, K=K)

    def __str__(self) -> str:
        return "Proximal Empirical Mode Decomposition (Prox-EMD)"

    def _classical_emd(self, signal: np.ndarray) -> np.ndarray:
        """Classical EMD used only to guess ``K`` and default penalties."""
        from pysdkit._emd.emd import EMD

        return np.asarray(EMD().fit_transform(signal), dtype=float)

    def _resolve_K(
        self, signal: np.ndarray, K: Optional[int]
    ) -> Tuple[int, np.ndarray]:
        emd_modes = self._classical_emd(signal)
        if K is None:
            K = self.K
        if K is None:
            K = int(emd_modes.shape[0])
        K = int(K)
        if K < 2:
            K = 2
        if emd_modes.shape[0] < K:
            pad = np.zeros((K - emd_modes.shape[0], signal.size))
            emd_modes = np.vstack([emd_modes, pad])
        elif emd_modes.shape[0] > K:
            head = emd_modes[: K - 1]
            tail = emd_modes[K - 1 :].sum(axis=0, keepdims=True)
            emd_modes = np.vstack([head, tail])
        return K, emd_modes

    def _default_penalties(
        self,
        emd_modes: np.ndarray,
        trend_op: sparse.csr_matrix,
        residue: np.ndarray,
        stage: int,
        reg_trend: str,
        reg_fluct: str,
        ext: str,
    ) -> Tuple[float, float]:
        """MATLAB defaults: EMD trend / remaining-mode norms, then /100 and /10."""
        # prox_emd.m: c1 from the current EMD IMF, c2 from the remaining modes.
        a_ref = emd_modes[stage]
        d_ref = emd_modes[stage + 1 :].sum(axis=0)
        Aa = trend_op @ a_ref
        Dd = extrema_operator(residue, kind=ext) @ d_ref
        if reg_trend == "l2":
            eps_a = float(np.dot(Aa, Aa) / 100.0)
        else:
            eps_a = float(np.abs(Aa).sum() / 100.0)
        if reg_fluct == "l2":
            eps_d = float(np.dot(Dd, Dd) / 10.0)
        else:
            eps_d = float(np.abs(Dd).sum() / 10.0)
        return max(eps_a, 1e-12), max(eps_d, 1e-12)

    def fit_transform(self, signal: ArrayLike, K: Optional[int] = None) -> np.ndarray:
        """
        Decompose a univariate signal with Prox-EMD.

        :param signal: real 1-D array of length ``N``
        :param K: optional override of the component count (IMFs + trend)
        :return: array of shape ``(K, N)``.  Rows ``0 … K-2`` are IMFs
                 (finest first); row ``K-1`` is the final trend.
                 The rows sum back to ``signal``.
        """
        x = _as_1d(signal)
        n = x.size
        K, emd_modes = self._resolve_K(x, K)
        n_stages = K - 1

        n_iter = [int(v) for v in _as_stage_list(self.max_iter, n_stages, 3000)]
        data_fid = [
            _norm_choice(v) for v in _as_stage_list(self.data_fid, n_stages, "l2")
        ]
        reg_trend = [
            _norm_choice(v) for v in _as_stage_list(self.reg_trend, n_stages, "l2")
        ]
        reg_fluct = [
            _norm_choice(v) for v in _as_stage_list(self.reg_fluct, n_stages, "l1")
        ]
        filt = [
            str(v).lower() for v in _as_stage_list(self.filt, n_stages, "laplacian")
        ]
        ext = [str(v).lower() for v in _as_stage_list(self.ext, n_stages, "d1")]
        eps_a_in = _as_stage_list(self.eps_a, n_stages, None)
        eps_d_in = _as_stage_list(self.eps_d, n_stages, None)

        results = np.zeros((K, n), dtype=float)
        residue = x.copy()
        trend = residue.copy()

        for k in range(n_stages):
            if filt[k] == "laplacian":
                A = laplacian_operator(n)
            elif filt[k] == "gradient":
                A = gradient_operator(n)
            else:
                raise ValueError("filt must be 'laplacian' or 'gradient'")
            D = extrema_operator(residue, kind=ext[k])

            eps_a = eps_a_in[k]
            eps_d = eps_d_in[k]
            def_a, def_d = self._default_penalties(
                emd_modes, A, residue, k, reg_trend[k], reg_fluct[k], ext[k]
            )
            if eps_a is None:
                eps_a = def_a
            if eps_d is None:
                eps_d = def_d

            fluct, trend = prox_split(
                residue,
                A,
                D,
                float(eps_a),
                float(eps_d),
                n_iter[k],
                data_fid=data_fid[k],
                reg_trend=reg_trend[k],
                reg_fluct=reg_fluct[k],
            )
            results[k] = fluct
            residue = trend

        results[K - 1] = trend
        # Keep the sequential IMFs, then close the budget on the trend so
        # the rows sum back to the input (same contract as classical EMD).
        results[-1] = x - results[:-1].sum(axis=0)
        self.imfs = results[:-1].copy()
        self.residue = results[-1].copy()
        return results

    def get_imfs_and_trend(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the last decomposition as ``(imfs, trend)``.

        :raises RuntimeError: if ``fit_transform`` has not been called yet
        """
        if self.imfs is None or self.residue is None:
            raise RuntimeError("call fit_transform before get_imfs_and_trend")
        return self.imfs, self.residue


def prox_emd(signal: ArrayLike, K: Optional[int] = None, **kwargs) -> np.ndarray:
    """
    Functional shortcut around :class:`ProxEMD`.

    :param signal: real 1-D signal
    :param K: number of components including the trend
    :param kwargs: forwarded to :class:`ProxEMD`
    :return: modes of shape ``(K, N)``
    """
    return ProxEMD(K=K, **kwargs).fit_transform(signal)
