r"""
Empirical Watershed Wavelet Transform (EWWT)
============================================

Classical 2-D empirical wavelets still live on a rigid geometry: Tensor EWT
tiles the Fourier plane with rectangles, Littlewood–Paley uses rings, and
curvelets use polar wedges.  Hurat, Alvarado and Gilles (2020) drop that
constraint.  Given an arbitrary partition :math:`\{\Omega_n\}` of the frequency
plane they build, for each region, a signed distance :math:`D_n` and a
Meyer-like filter

.. math::

   \widehat{\varphi}_n(\mathbf{k})
   =
   \begin{cases}
   1, & D_n(\mathbf{k}) > \tau,\\
   \cos\!\bigl(\tfrac{\pi}{2}\beta\bigl(\tfrac{\tau-D_n(\mathbf{k})}{2\tau}\bigr)\bigr),
   & |D_n(\mathbf{k})|\le\tau,\\
   0, & D_n(\mathbf{k}) < -\tau.
   \end{cases}

The partition itself is data-driven.  I first blur :math:`|\widehat{f}|` through
a discrete scale-space and keep the persistent maxima — those are the centres
of the harmonic modes.  I then invert the spectrum and run a marker-controlled
watershed, so the basin boundaries follow the valleys between those centres.
Because the supports are free, a diagonal texture is no longer forced into a
rectangle or a wedge.

**Reference**

.. epigraph::

   B. Hurat, Z. Alvarado, J. Gilles.
   *The Empirical Watershed Wavelet.*
   Journal of Imaging, 6(12):140, 2020.
   https://doi.org/10.3390/jimaging6120140

This notebook reproduces the paper figures with ``pysdkit.EWWT``:

* Figure 5 — step-by-step construction on Gilles' toy image
* Figure 7 — harmonic-mode coefficients of that toy image
* Figure 8 — unsupervised Outex texture segmentation

Paper defaults are :math:`\tau=0.1` and :math:`s_0=1`, except texture
segmentation which uses :math:`s_0=0.1` and a two-pixel edge exclusion.
"""

# %%
# 1. Imports
# ----------

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, uniform_filter, zoom

from pysdkit import EWWT, EWT, EWT2D
from pysdkit._ewt.ewwt import signed_distance_region
from pysdkit.data import load_ewwt_toy, load_outex_ground_truth, load_outex_mosaic

print(EWWT())

# %%
# 2. What I gain over a shaped 2-D EWT
# ------------------------------------
#
# A Tensor partition can only draw axis-aligned cuts.  A curvelet partition
# can only draw rays and rings.  If a harmonic mode sits on a diagonal ridge
# of the spectrum, those shapes either split the ridge or glue it to a
# neighbour.  The watershed does not care about the shape: it floods from
# each persistent peak and stops where two floods meet.

# %%
# 3. Paper Figure 5: step-by-step construction
# --------------------------------------------
#
# I start from Gilles' classic toy image (circle, rectangle and four
# oriented textures).  Panel (c) marks the persistent spectral maxima,
# (d) is the watershed partition, (e) merges conjugate basins because the
# image is real, and (f)–(h) build the empirical wavelet of the central
# (low-frequency) support.

toy = load_ewwt_toy()
ewwt = EWWT(tau=0.1, s0=1.0)
modes, extras = ewwt.fit_transform(toy, return_all=True)
print("EWWT modes on the toy image:", modes.shape[0])

spectrum = np.abs(np.fft.fftshift(np.fft.fft2(toy)))
h, w = toy.shape
cy, cx = h // 2, w // 2
central = extras["partition"] == extras["partition"][cy, cx]
distance = signed_distance_region(central)
central_idx = int(np.argmax([filt[cy, cx] for filt in extras["filters"]]))

fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.8))
panels = [
    (toy, "gray", "(a) original"),
    (np.log1p(spectrum), "gray", "(b) magnitude spectrum"),
    (np.zeros_like(toy), "gray", "(c) persistent maxima"),
    (extras["unpaired"], "tab20", "(d) watershed partition"),
    (extras["partition"], "tab20", "(e) paired regions"),
    (distance, "gray", "(f) signed distance"),
    (extras["filters"][central_idx], "gray", "(g) central wavelet"),
    (modes[central_idx], "gray", "(h) central coefficient"),
]
for ax, (img, cmap, title) in zip(axes.ravel(), panels):
    ax.imshow(img, cmap=cmap)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
axes[0, 2].scatter(
    extras["maxima"][:, 1], extras["maxima"][:, 0], c="white", s=16, marker="o"
)
fig.suptitle("Figure 5. Step-by-step construction of empirical watershed wavelets")
plt.tight_layout()
plt.show()

# %%
# 4. Paper Figures 6–7: harmonic-mode decomposition
# -------------------------------------------------
#
# The same toy image is made of four well-separated harmonic modes and two
# slightly blurred piecewise-constant blobs.  With the paper defaults the
# five energetic coefficients recover those components; their :math:`L^2`
# energies match Figure 7 to four decimals.  A slightly smaller scale-space
# step also keeps the near-empty edge basins shown in Figure 7 f--i.

recon = ewwt.inverse_transform(modes)
print(
    "relative reconstruction error:",
    float(np.linalg.norm(toy - recon) / np.linalg.norm(toy)),
)

ewwt_fine = EWWT(tau=0.1, s0=0.25)
modes_fine, extras_fine = ewwt_fine.fit_transform(toy, return_all=True)
energy = np.linalg.norm(modes_fine.reshape(modes_fine.shape[0], -1), axis=1)
order = np.argsort(energy)[::-1]
print("fine EWWT modes:", modes_fine.shape[0], "L2:", np.round(energy[order], 4))

fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
axes[0].imshow(toy, cmap="gray")
axes[0].set_title("(a) toy image")
axes[1].imshow(np.log1p(spectrum), cmap="gray")
axes[1].set_title("(b) magnitude spectrum")
axes[2].imshow(extras_fine["partition"], cmap="tab20")
axes[2].set_title("(c) EWWT partition")
for ax in axes:
    ax.axis("off")
fig.suptitle("Figure 6. Toy image, spectrum and detected partition")
plt.tight_layout()
plt.show()

n_show = min(9, modes_fine.shape[0])
n_cols = 4 if n_show > 6 else 3
n_rows = int(np.ceil(n_show / float(n_cols)))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 3.0 * n_rows))
axes = np.atleast_1d(axes).ravel()
letters = "abcdefghijklmnopqrstuvwxyz"
for i, idx in enumerate(order[:n_show]):
    coeff = modes_fine[idx]
    scale = np.max(np.abs(coeff)) + 1e-12
    axes[i].imshow(coeff / scale, cmap="gray", vmin=-1.0, vmax=1.0)
    axes[i].set_title(f"({letters[i]})  $L^2$ = {energy[idx]:.4f}")
    axes[i].axis("off")
for ax in axes[n_show:]:
    ax.axis("off")
fig.suptitle("Figure 7. Empirical watershed wavelet coefficients")
plt.tight_layout()
plt.show()

# %%
# 5. Paper Figure 8: Outex texture segmentation
# ---------------------------------------------
#
# I follow the pipeline of Huang et al. (2018) used in the EWWT paper:
# cartoon–texture split, wavelet features on the texture part, local
# :math:`L^2` energy in a :math:`19\times 19` window, then pixel-wise
# :math:`k`-means with cityblock distance.  The paper compares Curvelet-1
# EWT with EWWT; I rebuild a compact Curvelet-1 filter bank here so the
# two columns of Figure 8 can be drawn side by side.
#
# Outex mosaics are :math:`512\times 512`.  I resize them to
# :math:`256\times 256` so the gallery stays responsive; the five-region
# layout is unchanged.


def cartoon_texture(image, sigma=1.6):
    """Cheap cartoon / texture split: keep the oscillatory residual."""
    cartoon = gaussian_filter(image, sigma=sigma)
    texture = image - cartoon
    texture = texture - texture.mean()
    return texture


def energy_features(modes, win=19, drop_lowpass=True):
    """Local energy of each wavelet coefficient, paper §4.2."""
    feats = [uniform_filter(mode**2, size=win) for mode in modes]
    cube = np.stack(feats, axis=-1)
    if drop_lowpass and cube.shape[-1] > 1:
        dc_energy = []
        for mode in modes:
            spec = np.abs(np.fft.fftshift(np.fft.fft2(mode)))
            hh, ww = spec.shape
            dc_energy.append(
                spec[hh // 2 - 2 : hh // 2 + 3, ww // 2 - 2 : ww // 2 + 3].sum()
            )
        cube = np.delete(cube, int(np.argmax(dc_energy)), axis=-1)
    flat = cube.reshape(-1, cube.shape[-1])
    flat = (flat - flat.mean(axis=0)) / (flat.std(axis=0) + 1e-12)
    return flat


def kmeans_cityblock(features, k, n_iter=40, seed=0):
    """Lloyd iterations with the L1 distance used by the paper."""
    rng = np.random.default_rng(seed)
    centres = features[rng.choice(features.shape[0], size=k, replace=False)].copy()
    labels = np.zeros(features.shape[0], dtype=int)
    for _ in range(n_iter):
        dist = np.empty((features.shape[0], k), dtype=float)
        for j in range(k):
            dist[:, j] = np.abs(features - centres[j]).sum(axis=1)
        new_labels = dist.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            members = features[labels == j]
            if members.size:
                centres[j] = np.median(members, axis=0)
    return labels


def align_to_ground_truth(seg, gt):
    """Relabel clusters by majority overlap so the gray levels match GT."""
    mapping = {}
    used = set()
    for g in np.unique(gt):
        best, best_count = None, -1
        for s in np.unique(seg):
            if s in used:
                continue
            count = int(np.sum((gt == g) & (seg == s)))
            if count > best_count:
                best, best_count = s, count
        mapping[best] = int(g)
        used.add(best)
    aligned = np.zeros_like(seg)
    for src, dst in mapping.items():
        aligned[seg == src] = dst
    return aligned


def meyer_window(coord, left, right, tau):
    """1-D Meyer band-pass on a scalar coordinate grid."""
    out = np.zeros_like(coord, dtype=float)
    inside = (coord >= left + tau) & (coord <= right - tau)
    out[inside] = 1.0
    rise = (coord > left - tau) & (coord < left + tau)
    fall = (coord > right - tau) & (coord < right + tau)
    if tau > 0:
        beta = lambda x: np.clip(x, 0.0, 1.0) ** 4 * (
            35.0
            - 84.0 * np.clip(x, 0.0, 1.0)
            + 70.0 * np.clip(x, 0.0, 1.0) ** 2
            - 20.0 * np.clip(x, 0.0, 1.0) ** 3
        )
        out[rise] = np.sin(
            0.5 * np.pi * beta((coord[rise] - (left - tau)) / (2.0 * tau))
        )
        out[fall] = np.cos(
            0.5 * np.pi * beta((coord[fall] - (right - tau)) / (2.0 * tau))
        )
    return out


def curvelet1_modes(image, n_scales=4, n_angles=6):
    """
    Compact Curvelet-1 EWT: independent empirical scales and angles.

    This is the baseline used in Figure 8 of the EWWT paper.
    """
    img = np.asarray(image, dtype=float)
    hh, ww = img.shape
    spec = np.abs(np.fft.fftshift(np.fft.fft2(img)))
    yy, xx = np.mgrid[0:hh, 0:ww]
    cy, cx = hh // 2.0, ww // 2.0
    rho = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    theta = np.arctan2(yy - cy, xx - cx)

    r_int = np.clip(rho.astype(int), 0, int(rho.max()))
    radial = np.bincount(r_int.ravel(), spec.ravel(), minlength=int(rho.max()) + 1)
    radial /= np.maximum(np.bincount(r_int.ravel(), minlength=radial.size), 1)
    _, _, scale_bounds = EWT(K=n_scales, detect="locmax", log=1).fit_transform(
        radial, return_all=True
    )
    scale_edges = [0.0] + [
        float(b) * rho.max() / np.pi for b in np.atleast_1d(scale_bounds)
    ]
    scale_edges.append(float(rho.max()) + 1.0)

    n_bins = 180
    bins = np.linspace(-np.pi, np.pi, n_bins + 1)
    ang_idx = np.clip(np.digitize(theta.ravel(), bins) - 1, 0, n_bins - 1)
    angular = np.bincount(ang_idx, spec.ravel(), minlength=n_bins)
    angular /= np.maximum(np.bincount(ang_idx, minlength=n_bins), 1)
    _, _, ang_bounds = EWT(K=n_angles, detect="locmax", log=1).fit_transform(
        angular, return_all=True
    )
    ang_edges = [-np.pi] + [
        -np.pi + 2.0 * np.pi * float(b) / np.pi for b in np.atleast_1d(ang_bounds)
    ]
    ang_edges.append(np.pi)

    spectrum = np.fft.fftshift(np.fft.fft2(img))
    modes = []
    tau_r = 0.08 * rho.max()
    tau_a = 0.08
    for s in range(len(scale_edges) - 1):
        radial_win = meyer_window(rho, scale_edges[s], scale_edges[s + 1], tau_r)
        if s == 0:
            filt = radial_win
            coeff = np.fft.ifft2(np.fft.ifftshift(spectrum * filt))
            modes.append(np.real(coeff))
            continue
        for a in range(len(ang_edges) - 1):
            # Real images are conjugate-symmetric, so pair opposite wedges.
            ang_win = meyer_window(theta, ang_edges[a], ang_edges[a + 1], tau_a)
            ang_win += meyer_window(
                theta, ang_edges[a] - np.pi, ang_edges[a + 1] - np.pi, tau_a
            )
            filt = radial_win * np.clip(ang_win, 0.0, 1.0)
            if float(filt.max()) < 1e-6:
                continue
            coeff = np.fft.ifft2(np.fft.ifftshift(spectrum * filt))
            modes.append(np.real(coeff))
    return np.stack(modes, axis=0)


def segment_texture(texture, modes, gt, win):
    features = energy_features(modes, win=win, drop_lowpass=True)
    labels = kmeans_cityblock(features, k=len(np.unique(gt)), seed=1)
    return align_to_ground_truth(labels.reshape(gt.shape), gt)


size = 256
win = 19
gt_full = load_outex_ground_truth()
gt = zoom(gt_full.astype(float), size / float(gt_full.shape[0]), order=0).astype(int)
mosaic_ids = (3, 1, 29)

fig, axes = plt.subplots(3, 4, figsize=(11.2, 8.4))
col_titles = ["Original", "Ground Truth", "EWT-C1", "EWWT"]
for row, idx in enumerate(mosaic_ids):
    mosaic = load_outex_mosaic(idx).astype(float)
    mosaic = zoom(mosaic, size / float(mosaic.shape[0]), order=1)
    texture = cartoon_texture(mosaic)

    c1_modes = curvelet1_modes(texture, n_scales=4, n_angles=6)
    ewwt_tex = EWWT(tau=0.1, s0=0.1, edge_exclude=2)
    ew_modes = ewwt_tex.fit_transform(texture)

    seg_c1 = segment_texture(texture, c1_modes, gt, win=win)
    seg_ew = segment_texture(texture, ew_modes, gt, win=win)
    acc_c1 = float(np.mean(seg_c1 == gt))
    acc_ew = float(np.mean(seg_ew == gt))
    print(
        f"mosaic {idx:03d}: Curvelet-1 acc={acc_c1:.3f}   EWWT acc={acc_ew:.3f}   "
        f"modes C1={c1_modes.shape[0]} EWWT={ew_modes.shape[0]}"
    )

    panels = [mosaic, gt, seg_c1, seg_ew]
    cmaps = ["gray", "gray", "gray", "gray"]
    for col, (img, cmap) in enumerate(zip(panels, cmaps)):
        axes[row, col].imshow(img, cmap=cmap)
        axes[row, col].axis("off")
        if row == 0:
            axes[row, col].set_title(col_titles[col])
        if col == 2:
            axes[row, col].set_title(f"EWT-C1  acc={acc_c1:.2f}")
        if col == 3:
            axes[row, col].set_title(f"EWWT  acc={acc_ew:.2f}")

fig.suptitle("Figure 8. Outex segmentation with Curvelet-1 EWT and EWWT")
plt.tight_layout()
plt.show()

# %%
# 6. Tensor EWT on the same toy, for contrast
# -------------------------------------------
#
# Tensor EWT has to explain a diagonal mode with a rectangular tile.  I plot
# the first Tensor mode next to the strongest oscillatory EWWT coefficient.

tensor = EWT2D(K=4, method="tensor").fit_transform(toy)
osc = int(order[1])
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
axes[0].imshow(toy, cmap="gray")
axes[0].set_title("toy image")
axes[1].imshow(tensor[0], cmap="gray")
axes[1].set_title("Tensor EWT, first mode")
axes[2].imshow(modes_fine[osc], cmap="gray")
axes[2].set_title("EWWT, strongest texture mode")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()

# %%
# 7. Takeaways
# ------------
#
# * EWWT is still an empirical wavelet transform: the filters are built from
#   the spectrum, not from a prescribed dyadic grid.
# * The novelty is the **shape** of the supports.  Watershed basins follow
#   the spectrum, so a diagonal or curved ridge can stay in one mode.
# * Figure 5 is the whole pipeline: persistent maxima, watershed, conjugate
#   pairing, signed-distance filter, coefficient.
# * Figure 7 recovers the five meaningful components of the toy image; the
#   leftover basins are almost empty.
# * Figure 8 uses those adaptive supports as texture features.  A smaller
#   :math:`s_0` keeps more modes, which helps segmentation.
