"""Detectors (paper Sec. II D): a PSD, a low-frequency cutoff and the geometry of each interferometer, and the
time-domain noise covariance they imply.

A detector is one text file, two columns (frequency in Hz, ASD in 1/sqrt(Hz)) with an optional header:

    # name: A+              (default: the file stem)
    # quantity: asd         (or psd)
    # f_low: 10             (Hz)
    # sample_rate: 16384    (Hz; optional ceiling for the strain channel)
    # arm_angle: 90         (degrees; 60 for a triangle)
    # rotations: 0, 0       (degrees; one co-located interferometer per entry, independent noise)
    # source: ...

Files are found in the package's psds/ directory and in the directories of $MQNM_PSD_PATH; any path works too.
The interferometers of a network are co-located: time delays between sites are ignored.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.linalg import toeplitz

from .units import seconds_per_mass

PSD_DIR = Path(__file__).parent / "psds"
FFT_RESOLUTION = 64   # frequency step at most f_low / 64, to resolve the steep PSD just above f_low
N_FFT_MAX = 1 << 23   # largest FFT; it binds only for LISA sources below about 4e4 Msun
NYQUIST_FRACTION = 0.8  # scipy.signal.decimate: order-8 Chebyshev I, 0.05 dB ripple, last 20% for roll-off


@dataclass(frozen=True)
class Detector:
    """One interferometer."""
    name: str
    psd: Callable  # one-sided S(f), 1/Hz
    f_low: float
    arm_angle: float = 90.0  # degrees
    rotation: float = 0.0    # degrees, in-plane
    sample_rate: float = np.inf  # Hz; use the analysis grid alone if unspecified
    f_high: float = np.inf       # Hz; last tabulated frequency or upper science-band limit

    def pattern(self, theta: float, phi: float, psi: float) -> tuple[float, float]:
        """(F_+, F_x) for a source at (theta, phi) in the detector frame, polarization angle psi."""
        a, phi = np.radians(self.arm_angle), phi - np.radians(self.rotation)
        u, v = np.array([1.0, 0, 0]), np.array([np.cos(a), np.sin(a), 0])
        D = 0.5 * (np.outer(u, u) - np.outer(v, v))
        e_th = np.array([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)])
        e_ph = np.array([-np.sin(phi), np.cos(phi), 0.0])
        x, y = np.cos(psi) * e_th + np.sin(psi) * e_ph, -np.sin(psi) * e_th + np.cos(psi) * e_ph
        return float(np.sum(D * (np.outer(x, x) - np.outer(y, y)))), float(np.sum(D * (np.outer(x, y) + np.outer(y, x))))

    def noise_covariance(self, n: int, dt: float, m_f_det: float) -> np.ndarray:
        return noise_covariance(self.psd, self.f_low, n, dt, m_f_det, self.sample_rate, self.f_high)


def patch_psd(psd, f, f_low, f_high):
    """pyRing convention: use the inclusive in-band maximum and patch both endpoints."""
    band = (f >= f_low) & (f <= f_high)
    inside = (f > f_low) & (f < f_high)
    if not np.any(inside):
        raise ValueError(f"No frequency bins inside the trusted PSD band ({f_low}, {f_high}) Hz")
    values = psd(f[band])
    patched = np.empty_like(f, dtype=float)
    patched[band] = values
    patched[~inside] = 10.0 * np.max(values)
    return patched


@lru_cache(maxsize=16)
def noise_covariance(psd, f_low: float, n: int, dt: float, m_f_det: float, sample_rate=np.inf,
                     f_high=np.inf) -> np.ndarray:
    """Toeplitz covariance from the patched one-sided PSD. The assumed anti-alias low-pass sets the usable
    band only. No filter is applied to the signal. Cached across interferometers and sources sharing the grid."""
    dt_s = dt * seconds_per_mass(m_f_det)
    n_min = max(8 * n, int(FFT_RESOLUTION / (f_low * dt_s)))
    n_fft = min(1 << (n_min - 1).bit_length(), max(N_FFT_MAX, 8 * n))
    f = np.fft.rfftfreq(n_fft, dt_s)
    nyquist = 0.5 * min(sample_rate, 1 / dt_s)
    power = patch_psd(psd, f, f_low, min(f_high, NYQUIST_FRACTION * nyquist))
    return toeplitz(np.fft.irfft(power, n_fft)[:n] / (2 * dt_s))


def table_psd(f_tab, asd_tab) -> Callable:
    """S(f) from an ASD table, interpolated in log-log; held constant below the table, and continued above it by the
    power law of its last decade."""
    log_f, log_psd = np.log(f_tab), 2 * np.log(asd_tab)
    top = np.polyfit(log_f[f_tab >= f_tab[-1] / 10], log_psd[f_tab >= f_tab[-1] / 10], 1)

    def psd(f):
        x = np.log(np.maximum(f, f_tab[0]))
        return np.exp(np.where(x > log_f[-1], np.polyval(top, x), np.interp(x, log_f, log_psd)))
    return psd


def lisa_psd(f):
    """One LISA TDI channel (A or E) as a 60-degree interferometer: Robson, Cornish & Liu, arXiv:1803.01944,
    Eqs. 10-14, with the galactic foreground after 4 years (set to zero above 0.05 Hz, where it is below e^-60 of its
    peak)."""
    arm, f_star = 2.5e9, 299792458.0 / (2 * np.pi * 2.5e9)
    f = np.maximum(f, 1e-5)
    p_oms = 1.5e-11 ** 2 * (1 + (2e-3 / f) ** 4)
    p_acc = 3e-15 ** 2 * (1 + (0.4e-3 / f) ** 2) * (1 + (f / 8e-3) ** 4)
    p_n = (p_oms + 2 * (1 + np.cos(f / f_star) ** 2) * p_acc / (2 * np.pi * f) ** 4) / arm ** 2
    alpha, beta, kappa, gamma, f_knee = 0.138, -221.0, 521.0, 1680.0, 1.13e-3
    fc = np.minimum(f, 0.05)
    s_c = np.where(f < 0.05, 1.8e-44 * fc ** (-7 / 3) * np.exp(-fc ** alpha + beta * fc * np.sin(kappa * fc))
                   * (1 + np.tanh(gamma * (f_knee - fc))), 0.0)
    return p_n * (1 + 0.6 * (f / f_star) ** 2) + 3 / 20 * s_c


ANALYTIC = {"LISA": dict(psd=lisa_psd, f_low=1e-4, arm_angle=60.0, rotations=(0.0, 45.0),
                         sample_rate=4.0, f_high=1.0)}


def read(path) -> list[Detector]:
    """The interferometers described by one PSD file."""
    return list(_read(str(Path(path).resolve()), Path(path).stat().st_mtime))


@lru_cache(maxsize=64)
def _read(path, mtime) -> tuple[Detector, ...]:
    """read(), cached by file and modification time."""
    head = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("#") and ":" in line:
            k, v = line[1:].split(":", 1)
            head[k.strip()] = v.strip()
    f, a = np.loadtxt(path, unpack=True)
    asd = np.sqrt(a) if head.get("quantity", "asd") == "psd" else a
    rotations = [float(r) for r in head.get("rotations", "0").split(",")]
    psd = table_psd(f, asd)
    f_low = max(float(head.get("f_low", f[0])), f[0])
    rate = float(head.get("sample_rate", np.inf))
    return tuple(Detector(head.get("name", Path(path).stem), psd, f_low, float(head.get("arm_angle", 90)), r,
                          rate, f[-1]) for r in rotations)


def available() -> dict:
    """name -> file (or the analytic PSD's name) for every detector on the search path."""
    dirs = [PSD_DIR] + [Path(p) for p in os.environ.get("MQNM_PSD_PATH", "").split(os.pathsep) if p]
    found = dict.fromkeys(ANALYTIC, "analytic")
    for d in dirs:
        for p in sorted(d.glob("*.txt")):
            name = next((ln.split(":", 1)[1].strip() for ln in p.read_text().splitlines()[:20]
                         if ln.startswith("# name:")), p.stem)
            if name in found:
                raise ValueError(f"two detectors named {name}: {found[name]} and {p}")
            found[name] = p
    return found


def network(*names) -> tuple[Detector, ...]:
    """Co-located interferometers of the named detectors (or PSD files): network("ET-D"), network("A+")."""
    out = []
    for name in names:
        if Path(name).is_file():
            out += read(name)
        elif name in ANALYTIC:
            spec = dict(ANALYTIC[name])
            rotations = spec.pop("rotations")
            out += [Detector(name, rotation=r, **spec) for r in rotations]
        else:
            out += read(available()[name])
    return tuple(out)
