"""Injections: the criteria evaluated on given data, an NR simulation or the model itself (paper App. C, Fig. 11).

The forecast averages the criteria over the prior and the noise. An injection fixes the signal: d = k h + n, with h a
given strain (an SXS simulation, or a draw from the prior), k the loudness that gives the forecast rho_220, and n the
noise. The forecast and the injection use the same Problem, so they cannot drift apart. Injections of the model itself
(a QNM sum with amplitudes drawn from the prior) are the control of `inject`.

Whitened design Z = U diag(s) W^T at unit scale; at scale alpha the mode-X rows M_X = W[(X, J + X), :] give D, A and
lambda_j = d_j / a_j in their common eigenbasis V (detection.eigenbasis). The posterior mean in prior-normalised
coordinates is u_X = M_X diag(alpha s / (1 + alpha^2 s^2)) U^T y, y = N^(-1/2) d, and the realized leave-one-out ln B
(Savage-Dickey, mode X against the set without it, every other mode marginalised) is

    ln B_X = 1/2 sum_j (V^T u_X)_j^2 / a_j - 1/2 sum_j ln(1 + lambda_j),      z_X^2 = 2 ln B_X + sum_j ln(1 + lambda_j).

Noise is white in the whitened space, so U^T w ~ N(0, I) exactly, and its average is exact:
E_n[z^2] = z^2_clean + sum_j (V^T M diag(f^2) M^T V)_jj / a_j, f = alpha s / (1 + alpha^2 s^2). Over prior and noise,
z^2 = sum_j lambda_j chi^2_1, so Pr(ln B <= b) is exact (`cdf_lnB`); prior draws must give a uniform PIT (the control).

NR strain. SXS runs are read with the `sxs` package (optional dependency `mqnm[nr]`): t = 0 at the peak of |h_22|,
times in M_f, amplitudes r h / M (M the initial total mass), m > 0 harmonics with l <= 8; m < 0 follow by equatorial
symmetry. The cache is keyed by run and grid. `SXS_RUNS` is the paper's list (data/nr/), `select_sxs` rebuilds it.

NR amplitudes (paper App. A, Fig. 8). `jaxqualin` reads the QNM amplitudes that jaxqualin fits to 516 SXS runs (Cheung et
al., arXiv:2310.04489; data/jaxqualin/), at the peak of |h_22|, in r h / M; `coverage` gives, per mode, the fraction of
runs whose amplitude lies inside the central 95% of the run's own prior (|C|^2 / sigma^2 ~ Exp(1)).
"""

import csv
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import design, detection, prior as priors
from .detection import Problem
from .forecast import Settings, _network
from .source import Binary
from .spectrum import Label, mode, mode_set, modes, ylm

SXS_TAG = "v3.0.0"
SXS_RUNS = Path(__file__).parent / "data" / "nr" / "sxs_aligned_v3.0.0.csv"
JAXQUALIN = Path(__file__).parent / "data" / "jaxqualin" / "SXS_results_latest.csv"
LNB_THRESHOLD = 3.0  # the Bayes criterion


# NR strain -----------------------------------------------------------------------------------------------------------

@dataclass
class Strain:
    """A ringdown strain on a time grid: h_lm (m > 0) in r h / M, t in M_f from the peak of |h_22|."""
    name: str
    binary: Binary   # sets the prior widths
    chi_f: float     # the remnant spin: sets the QNM frequencies
    t: np.ndarray
    h: dict          # (l, m) -> complex array on t
    truncated: bool = False  # the NR waveform ended before the requested grid did

    def observed(self, iota: float, phi: float) -> np.ndarray:
        """h = h_+ - i h_x at (iota, phi), with h_{l,-m} = (-1)^l conj(h_lm)."""
        return sum(h * ylm(-2, l, m, iota, phi) + (-1) ** l * np.conj(h) * ylm(-2, l, -m, iota, phi)
                   for (l, m), h in self.h.items())


def nr_cache() -> Path:
    return Path(os.environ.get("MQNM_NR_CACHE", Path.home() / ".cache" / "mqnm" / "nr"))


def sxs_strain(sxs_id, cache=None, l_max=8, dt=0.1, t_end=120.0) -> Strain:
    """SXS:BBH:<sxs_id>, sampled up to t_end or the last available NR sample, whichever comes first."""
    sid = f"{int(sxs_id):04d}"
    # Legacy <id>.npz files can contain extrapolated samples with no record of the original end time.
    path = Path(cache or nr_cache()) / f"{sid}_l{l_max}_dt{dt}_t{t_end}.npz"
    if not path.exists():
        _download(sid, path, l_max, dt, t_end)
    z = np.load(path)
    h = {(int(l), int(m)): z["h"][k] for k, (l, m) in enumerate(z["lm"])}
    return Strain(sid, Binary(float(z["q"]), float(z["chi1"]), float(z["chi2"])), float(z["chi_f"]), z["t"], h,
                  truncated=bool(z["truncated"]))


def _download(sid, path, l_max, dt, t_end):
    import sxs
    sxs.Simulations.load(tag=SXS_TAG)
    sim = sxs.load(f"SXS:BBH:{sid}", progress=False, ignore_deprecation=True)
    md, h = sim.metadata, sim.h
    m_rem = md["remnant_mass"]
    t_peak = h.t[np.argmax(np.abs(h.data[:, h.index(2, 2)]))]
    t = np.arange(0, t_end, dt)
    t_sxs = t_peak + m_rem * t
    keep = t_sxs <= h.t[-1]
    h = h.interpolate(t_sxs[keep])
    lm = [(l, m) for l in range(2, l_max + 1) for m in range(1, l + 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, t=t[keep], truncated=not keep.all(), lm=np.array(lm),
             h=np.array([h.data[:, h.index(l, m)] for l, m in lm]),
             chi_f=md["remnant_dimensionless_spin"][2], M_rem=m_rem, q=md["reference_mass_ratio"],
             chi1=md["reference_dimensionless_spin1"][2], chi2=md["reference_dimensionless_spin2"][2])


def sxs_runs(path=SXS_RUNS) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def select_sxs(extra=(180,)) -> list[dict]:
    """Every aligned-spin, quasi-circular BBH of the SXS catalogue: not deprecated, |chi_perp| < 1e-3 for both bodies,
    reference eccentricity < 0.01 or not given, chi_f >= 0; plus the runs in `extra` (SXS:BBH:0180, deprecated)."""
    import pandas as pd
    import sxs
    df = sxs.Simulations.load(tag=SXS_TAG).dataframe.BBH
    df = df.loc[:, ~df.columns.duplicated()]

    def num(c):
        return pd.to_numeric(df[c], errors="coerce")
    e = num("reference_eccentricity")
    sel = ((num("reference_chi1_perp").abs() < 1e-3) & (num("reference_chi2_perp").abs() < 1e-3)
           & ((e < 1e-2) | e.isna()) & (num("remnant_dimensionless_spin_z") >= 0)
           & num("reference_mass_ratio").notna())
    sel = sel & ~df["deprecated"].fillna(False).astype(bool) | df.index.isin([f"SXS:BBH:{n:04d}" for n in extra])
    return [dict(sxs=str(name).split(":")[-1].split("v")[0], q=num("reference_mass_ratio")[name],
                 chi1=num("reference_dimensionless_spin1_z")[name], chi2=num("reference_dimensionless_spin2_z")[name],
                 chi_f=num("remnant_dimensionless_spin_z")[name], m_f=num("remnant_mass")[name])
            for name in sorted(df.index[sel])]


# NR amplitudes: the jaxqualin catalogue ------------------------------------------------------------------------------

def jaxqualin(path=JAXQUALIN) -> list[dict]:
    """Runs with chi_rem >= 0 that list the 220: sxs, chi_f, binary and C = {Label: complex amplitude}. Kept: linear
    modes fitted in their own harmonic, stable (A > 1e-10 and A_hi - A_low < A). Prograde amplitudes are spheroidal
    (the harmonic amplitude divided by the mixing coefficient c_l at the catalogue's chi_rem, phase exp(-i phi));
    mirror modes keep the harmonic amplitude A."""
    runs = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            chi, lab = float(row["chi_rem"]), row["mode"]
            if chi < 0 or lab == "constant" or "x" in lab:
                continue
            l, m, n = (int(x) for x in lab.split("."))
            mirror, l = l < 0, abs(l)
            A, spread = float(row["A"]), float(row["A_hi"]) - float(row["A_low"])
            run = runs.setdefault(row["SXS_num"], dict(sxs=row["SXS_num"], chi_f=chi, C={}, binary=Binary(
                float(row["q"]), float(row["chi_1_z"]), float(row["chi_2_z"]))))
            if (l, m) != (int(row["l"]), int(row["m"])) or A < 1e-10 or spread > A:
                continue
            if mirror:
                run["C"][Label(l, m, n, True)] = A
            else:
                c_l = dict(mode(chi, Label(l, m, n, False)).mixing)[l]
                run["C"][Label(l, m, n, False)] = A * np.exp(-1j * float(row["phi"])) / c_l
    return [r for r in runs.values() if Label(2, 2, 0, False) in r["C"]]


def coverage(runs, lab: Label, prior="pn", level=0.95):
    """(runs listing the mode, fraction of them inside the central `level` of their own prior)."""
    pr = priors.get(prior) if isinstance(prior, str) else prior
    z = np.array([abs(r["C"][lab]) ** 2 / pr.width(lab, r["binary"]) ** 2 for r in runs if lab in r["C"]])
    lo, hi = -np.log(1 - (1 - level) / 2), -np.log((1 - level) / 2)
    return len(z), float(np.mean((z > lo) & (z < hi))) if len(z) else float("nan")


# Readings on given data ----------------------------------------------------------------------------------------------

class Readings:
    """The Bayes criterion for one Problem at amplitude scale alpha: lambda, the expected ln B, and ln B realized on
    given data."""

    def __init__(self, pb: Problem, alpha: float):
        self.pb = pb
        self.V, d, self.a = detection.eigenbasis(pb, alpha)
        self.live = d > 0
        self.lam = np.where(self.live, d / np.maximum(self.a, 1e-300), 0.0)
        self.f = alpha * pb.s / (1 + (alpha * pb.s) ** 2)
        self.occ = 0.5 * np.sum(np.log1p(self.lam), axis=1)
        Cn = np.einsum("jak,k,jbk->jab", pb.M, self.f ** 2, pb.M)
        self.noise_z2 = np.sum(np.einsum("jak,jab,jbk->jk", self.V, Cn, self.V) / np.maximum(self.a, 1e-300)
                               * self.live, axis=1)

    @property
    def expected_lnB(self):
        return detection.expected_lnB(self.lam)

    def lnB(self, c) -> np.ndarray:
        """Realized ln B per mode from channel coordinates c = U^T y, shape (k,) or (n, k) -> (n, J)."""
        u = np.einsum("jak,k,nk->nja", self.pb.M, self.f, np.atleast_2d(c))
        v = np.einsum("jab,nja->njb", self.V, u)
        return 0.5 * np.sum(np.where(self.live, v ** 2 / np.maximum(self.a, 1e-300), 0.0), axis=-1) - self.occ


def cdf_lnB(lam, b) -> np.ndarray:
    """Prior-predictive Pr(ln B <= b) per mode; lam (J, 2), b (J,) or (J, n). NaN for modes the data do not see.
    detection.p_exclude is the tail of sum_j C_j^2 / delta_j^2 = z^2 / 2."""
    b = np.asarray(b, float)
    b = b[:, None] if b.ndim == 1 else b
    z = 2 * b + np.sum(np.log1p(lam), axis=-1)[:, None]
    out = np.stack([np.where(z[:, i] <= 0, 0.0, 1.0 - detection.p_exclude(lam, np.maximum(z[:, i], 0.0)[:, None] / 2))
                    for i in range(z.shape[1])], axis=1)
    out[np.sum(lam, axis=-1) <= 0] = np.nan
    return out


def _l_dot(L, x):
    """N^(1/2) x for block-diagonal N = L L^T; x has rows stacked as the blocks, any trailing shape."""
    rows = np.cumsum([0] + [len(b) for b in L])
    return np.concatenate([b @ x[i:k] for b, i, k in zip(L, rows, rows[1:])])


def inject(strain: Strain, network="ET-D", prior="pn", settings=Settings(), rhos=(30, 100, 300, 1000),
           n_noise=20, n_ctrl=4, fail_factor=3.0, seed=None) -> dict:
    """The forecast against the criteria realized on `strain`, at each forecast rho_220 in `rhos`.

    The loudness k (one distance) scales the prior widths and the strain together, fixed by the forecast rho_220 of the
    220 (prior width, QNMs at strain.chi_f). Returns arrays over (rho, mode): lam, E (expected ln B), clean (realized,
    noise-free), noise (n_noise draws), noise_mean (exact noise average); the control: ctrl_pit and fail_pit, the
    prior-predictive CDF of ln B for n_ctrl prior draws (uniform) and for draws at fail_factor times the width (not).
    If the NR waveform ends early, the fit stops at the last available sample. n_samples records the fitted length.
    """
    rng = np.random.default_rng(seed)
    net = _network(network)
    pr = priors.get(prior) if isinstance(prior, str) else prior
    st = settings
    labels = mode_set(st.l_max, st.n_max, st.mirrors)
    lab220 = [Label(2, 2, 0)]

    def problem(labs, widths, t0, duration, dt):
        G, N = design.build(modes(strain.chi_f, labs), net, design.TimeGrid(t0, duration, dt), st.iota, st.phi, st.sky,
                            st.m_f_det)
        return G, detection.problem(G, N, design.real_covariance(widths))

    times = design.TimeGrid(st.t0, st.duration, st.dt).times
    if len(strain.t) < 2 or not len(times):
        raise ValueError(f"{strain.name}: insufficient samples for the analysis window")
    i0 = int(round((st.t0 - strain.t[0]) / (strain.t[1] - strain.t[0])))
    n = min(len(times), len(strain.t) - i0)
    if i0 < 0 or n <= 0 or (n < len(times) and not strain.truncated):
        raise ValueError(f"{strain.name}: analysis window outside the strain")
    if not np.allclose(strain.t[i0:i0 + n], times[:n]):
        raise ValueError("the analysis window is not on the strain's time grid")
    if n < len(times):
        warnings.warn(f"SXS:BBH:{strain.name} ends at {times[n - 1]:g} M_f on this grid. "
                      f"Using {n} of {len(times)} samples.", stacklevel=2)

    # Keep the reference SNR fixed when the NR data shorten the fit.
    _, pb1 = problem(lab220, pr.widths(strain.binary, lab220), *st.rho_window)
    rho1 = float(np.sqrt(np.sum(pb1.s ** 2)))
    widths = pr.widths(strain.binary, labels)
    G, pb = problem(labels, widths / rho1, st.t0, n * st.dt, st.dt)
    p = np.sqrt(np.diag(design.real_covariance(widths)))  # theta widths, r h / M

    h = strain.observed(st.iota, st.phi)[i0:i0 + n]
    d_h = np.concatenate([(complex(*det.pattern(*st.sky)) * h).real for det in net])
    y_h = detection.whiten(pb.L, d_h)
    c_h = pb.U.T @ y_h

    J, acc = len(labels), {k: [] for k in ("lam", "E", "clean", "noise", "noise_mean", "ctrl_pit", "fail_pit")}
    for rho in rhos:
        k = rho / rho1
        R = Readings(pb, rho)
        acc["lam"].append(R.lam)
        acc["E"].append(R.expected_lnB)
        acc["clean"].append(R.lnB(k * c_h)[0])
        acc["noise"].append(R.lnB(k * c_h[None, :] + rng.standard_normal((n_noise, len(pb.s)))))
        acc["noise_mean"].append(acc["clean"][-1] + 0.5 * R.noise_z2)
        for name, fac in (("ctrl", 1.0), ("fail", fail_factor)):
            theta = fac * k * p * rng.standard_normal((n_ctrl, 2 * J))
            d = theta @ G.T + _l_dot(pb.L, rng.standard_normal((n_ctrl, G.shape[0])).T).T
            lb = R.lnB(detection.whiten(pb.L, d.T).T @ pb.U)
            acc[name + "_pit"].append(cdf_lnB(R.lam, lb.T).T)
    out = {k: np.array(v) for k, v in acc.items()}
    return dict(out, name=strain.name, q=strain.binary.q, chi1=strain.binary.chi1, chi2=strain.binary.chi2,
                chi_f=strain.chi_f, rho1=rho1, rhos=np.array(rhos, float), labels=np.array([str(x) for x in labels]),
                n_samples=n, resid_frac=1 - np.sum(c_h ** 2) / np.sum(y_h ** 2))


def detections(run: dict, exclude=("200",)) -> dict:
    """Per (rho, mode): detected by the forecast (E[ln B] > 3) and on the injection (noise-averaged ln B > 3); modes
    in `exclude` are False in both (NR h_20 depends on the extraction, CCE or not)."""
    keep = ~np.isin(run["labels"], exclude)
    return dict(forecast=(run["E"] > LNB_THRESHOLD) & keep, injection=(run["noise_mean"] > LNB_THRESHOLD) & keep)

