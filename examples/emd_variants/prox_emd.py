r"""
Proximal Empirical Mode Decomposition (Prox-EMD)
================================================

**Prox-EMD** keeps the sequential IMF / trend split of classical EMD, but I
replace the sifting loop by a convex program.  Huang's sifting builds cubic
spline envelopes, subtracts their mean, and repeats until a heuristic stop.
That loop depends on the interpolant, dislikes flat segments, and has no
convergence proof.  Pustelnik, Borgnat and Flandrin (2014) write the same
split as

.. math::

   (a_k, d_k)
   =
   \arg\min_{a,\,d}
   \|a_{k-1} - a - d\|_p
   + c_1 \|A a\|_q
   + c_2 \|D_k d\|_r ,

where :math:`a_0 = x`.  The operator :math:`A` is a gradient or a Laplacian,
so :math:`\|A a\|` asks the trend to be smooth — or, with an :math:`\ell_1`
penalty, piecewise smooth.  The operator :math:`D_k` is built from the
extrema of the current residue and encodes the zero-mean-envelope rule
without drawing splines:

.. math::

   \frac{
     d[t_\ell]
     + \alpha_\ell\, d[t_{\ell-1}]
     + \beta_\ell\, d[t_{\ell+1}]
   }{\alpha_\ell + \beta_\ell}
   \;\approx\; 0.

Because the problem is convex, a proximal solver converges.  I can also
choose :math:`\ell_1` versus :math:`\ell_2` penalties, which is how Prox-EMD
handles rectangular trends and gated oscillations that make ordinary EMD
ring.

**Reference**

.. epigraph::

   N. Pustelnik, P. Borgnat, P. Flandrin.
   *Empirical Mode Decomposition revisited by multicomponent non smooth
   convex optimization.* Signal Processing, 102:313–331, 2014.
   https://doi.org/10.1016/j.sigpro.2014.03.014

This notebook uses ``pysdkit.ProxEMD``.
"""

# %%
# 1. Imports
# ----------

import numpy as np
import matplotlib.pyplot as plt

from pysdkit import EMD, ProxEMD
from pysdkit.plot import plot_IMFs

print(ProxEMD())

# %%
# 2. Why I leave sifting behind
# -----------------------------
#
# In classical EMD the local mean is an *interpolant* of extrema.  If the
# signal sits on a plateau, the spline still invents a gentle curve and the
# IMF picks up ripples that were never in the data.  Prox-EMD never builds
# that spline.  I only look at the extrema through :math:`D_k`, and I let
# the trend penalty decide whether a jump is allowed.
#
# The sequential loop is the same as EMD: extract :math:`d_1`, keep
# :math:`a_1`, then split :math:`a_1` again.  The last residue is the trend.

# %%
# 3. Two tones — the easy check
# -----------------------------
#
# I start with a slow carrier plus a faster tone.  Both EMD and Prox-EMD
# should recover the two oscillations; this cell is only a sanity plot.

n = 400
t = np.linspace(0.0, 1.0, n, endpoint=False)
slow = np.sin(2.0 * np.pi * 4.0 * t)
fast = 0.55 * np.sin(2.0 * np.pi * 26.0 * t)
two_tone = slow + fast

prox = ProxEMD(K=2, max_iter=2500, eps_a=0.08, eps_d=0.4)
modes = prox.fit_transform(two_tone)
plot_IMFs(two_tone, modes)
plt.suptitle("Prox-EMD on a two-tone mixture", y=1.02)
plt.tight_layout()
plt.show()

# %%
# 4. Rectangular trend — where Prox-EMD is different
# --------------------------------------------------
#
# Paper Fig. 5 adds a chirp to a rectangular pedestal.  Classical EMD
# treats the flat top as something that still needs a local mean, so the
# IMF rings near the jumps.  I give Prox-EMD an :math:`\ell_1` Laplacian
# on the trend, which *likes* piecewise-constant signals.

trend = np.where((t > 0.22) & (t < 0.72), 1.0, 0.0)
chirp = 0.40 * np.sin(2.0 * np.pi * (8.0 * t + 10.0 * t**2))
rect_sig = trend + chirp

emd_modes = EMD(max_imfs=3).fit_transform(rect_sig)
prox_rect = ProxEMD(
    K=2,
    max_iter=3500,
    eps_a=0.05,
    eps_d=0.5,
    reg_trend="l1",
    reg_fluct="l1",
).fit_transform(rect_sig)

fig, axes = plt.subplots(3, 2, figsize=(9.5, 6.4), sharex=True)
axes[0, 0].plot(t, rect_sig, color="0.2")
axes[0, 0].set_title("input: rectangle + chirp")
axes[0, 1].plot(t, trend, color="#1f4e79", label="true trend")
axes[0, 1].plot(t, chirp, color="#c45c26", label="true chirp")
axes[0, 1].legend(fontsize=8, loc="upper right")
axes[0, 1].set_title("ground truth")
axes[1, 0].plot(t, emd_modes[0], color="#c45c26")
axes[1, 0].set_title("EMD first IMF")
axes[1, 1].plot(t, emd_modes[-1], color="#1f4e79")
axes[1, 1].set_title("EMD residue")
axes[2, 0].plot(t, prox_rect[0], color="#c45c26")
axes[2, 0].set_title("Prox-EMD IMF")
axes[2, 1].plot(t, prox_rect[1], color="#1f4e79")
axes[2, 1].set_title("Prox-EMD trend")
for ax in axes.ravel():
    ax.grid(True, alpha=0.25)
plt.tight_layout()
plt.show()

print(
    "corr(Prox IMF, chirp) =",
    float(np.corrcoef(prox_rect[0], chirp)[0, 1]),
    "| corr(Prox trend, rectangle) =",
    float(np.corrcoef(prox_rect[1], trend)[0, 1]),
)

# %%
# 5. Three components, including a gated oscillation
# --------------------------------------------------
#
# The MATLAB ``run.m`` demo mixes two chirps with a low-frequency term
# that is switched on and off.  The flat gaps are exactly where I want
# the variational split: the IMF should stay quiet there instead of
# inventing a local mean.

N = 500
k = np.arange(N, dtype=float)
imf1 = 2.0 * np.sin(2.0 * np.pi * (0.15 * k + 0.05 * k**2 / N))
window = np.exp(-0.5 * ((k - N / 2.0) / (N / 3.0)) ** 2)
imf2 = window * np.sin(2.0 * np.pi * (0.10 * k + 0.05 * k**2 / N))
gate = np.r_[np.zeros(125), np.ones(200), np.zeros(100), np.ones(75)]
trend3 = 0.5 * np.sin(2.0 * np.pi * 0.01 * k) * gate
mix = imf1 + imf2 + trend3

prox3 = ProxEMD(
    K=3,
    max_iter=[2000, 4000],
    eps_a=[0.05, 0.01],
    eps_d=[0.5, 0.2],
    reg_trend=["l1", "l1"],
    reg_fluct=["l1", "l1"],
)
modes3 = prox3.fit_transform(mix)

fig, axes = plt.subplots(4, 2, figsize=(9.5, 7.2), sharex=True)
truth = [mix, imf1, imf2, trend3]
labels = ["mixture", "true IMF 1", "true IMF 2", "true gated trend"]
for i in range(4):
    axes[i, 0].plot(k, truth[i], color="0.25")
    axes[i, 0].set_ylabel(labels[i], fontsize=8)
    if i == 0:
        axes[i, 1].plot(k, mix, color="0.25")
        axes[i, 1].set_ylabel("mixture", fontsize=8)
    else:
        axes[i, 1].plot(k, modes3[i - 1], color="#c45c26")
        axes[i, 1].set_ylabel("Prox-EMD", fontsize=8)
    for ax in axes[i]:
        ax.grid(True, alpha=0.25)
axes[0, 0].set_title("ground truth")
axes[0, 1].set_title("Prox-EMD")
plt.tight_layout()
plt.show()

# %%
# 6. Takeaways
# ------------
#
# * Prox-EMD is still sequential, like EMD, so I read the rows as IMF 1,
#   IMF 2, …, trend.
# * The gain shows up on **flat or gated** pieces: an :math:`\ell_1`
#   trend penalty can keep a rectangle or a switch, while sifting tends
#   to ring.
# * I need to set the penalties ``eps_a`` / ``eps_d``.  When I leave them
#   empty, the class copies the MATLAB rule and calibrates them from a
#   first classical EMD.
