"""Figure 11: the forecast against NR injections.

The archived figure uses 593 SXS v3.0.0 runs. The current selection retains 570 with measured eccentricity < 0.01.
Each aligned-spin, quasi-circular binary is injected into ET-D at seven values
of rho_220. (a, b): the fraction of runs in which a mode is detected, by the forecast (solid: E_d[ln B] >= 3) and on
the injected NR strain (dashed: the realized ln B >= 3, averaged over 20 noise draws). (c): detected modes per run,
mean and 16-84% range over the runs. The 200 is left out: NR h_20 depends on how the waveform is extracted.
t0 = 10 M_f, PN prior, e_OT = 10.
"""

import matplotlib.pyplot as plt
import numpy as np

from mqnm import io
from mqnm.plots import save
from mqnm.runs import sxs_ids, injection_chunk, injection_merge

NAME = "fig11_nr_validation"
# the runs are listed in mqnm/data/nr/; their strains come from the package `sxs`, or a cache in $MQNM_NR_CACHE
CONFIG = dict(network=["ET-D"], prior=dict(preset="pn"),
              injection=dict(rho_220=[30, 55, 100, 170, 300, 550, 1000], n_noise=20, n_ctrl=4, fail_factor=3.0,
                             seed=20261112, exclude=["200"]))
N_CHUNKS = 60


def chunks():
    ids = sxs_ids(CONFIG)
    return [f"{len(ids[i::N_CHUNKS])} SXS runs, every {N_CHUNKS}th from the {i}th" for i in range(N_CHUNKS)]


def compute_chunk(i, run_dir):
    return injection_chunk(CONFIG, run_dir, (i, N_CHUNKS))


def merge(run_dir, stem):
    return injection_merge(CONFIG, run_dir, stem)


GROUPS = (("221", "210"), ("330", "440", "550"))
XL = (25, 1200)


def plot(data, out):
    z, _ = io.load(data)
    rhos, names, F, R = z["rhos"], list(z["names"]), z["forecast"], z["injection"]
    fig, axes = plt.subplots(1, 3, layout="constrained", figsize=(12, 3.8))
    k = 0
    for ax, group in zip(axes[:2], GROUPS):
        for m in group:
            j, c = names.index(m), f"C{k}"
            ax.plot(rhos, F[:, :, j].mean(0), color=c, label=f"${m}$ forecast")
            ax.plot(rhos, R[:, :, j].mean(0), color=c, ls="--", marker="o", ms=4, label=f"${m}$ NR")
            k += 1
        ax.set(xscale="log", xlim=XL, ylim=(-0.03, 1.1), xlabel=r"$\rho_{220}$", ylabel="detection fraction")
        ax.legend(fontsize="small")
    for N, c, lab, ls, f in ((F.sum(2), "k", "forecast", "-", 0.97), (R.sum(2), "C3", "NR", "--", 1.03)):
        mean, lo, hi = N.mean(0), np.percentile(N, 16, axis=0), np.percentile(N, 84, axis=0)
        axes[2].errorbar(rhos * f, mean, yerr=[mean - lo, hi - mean], color=c, ls=ls, marker="o", ms=3, capsize=2,
                         label=lab)
    axes[2].set(xscale="log", xlim=XL, ylim=(0, 10), xlabel=r"$\rho_{220}$", ylabel="detected modes")
    axes[2].legend(loc="upper left")
    for ax, t in zip(axes, "abc"):
        ax.set_title(f"({t})", loc="left")
    fig.suptitle(f"{F.shape[0]} SXS runs in ET; the 200 is left out", fontsize="medium")
    save(fig, out)
    plt.close(fig)
    return out
