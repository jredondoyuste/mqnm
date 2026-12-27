"""Identities that catch real errors. The numbers of the paper are checked against stored outputs outside this repo."""

import os

import numpy as np
import pytest

from mqnm import Binary, Label, Prior, detection, mode_set
from mqnm.detectors import available, network, read

B = Binary(2.0, 0.6, -0.3)


def test_prior_families():
    labels = mode_set()
    assert len(labels) == 480
    full = Prior().widths(B, labels)
    for prior, family in [(Prior(mirror_base=0), lambda x: x.mirror), (Prior(m0_fraction=0), lambda x: x.m == 0)]:
        w = prior.widths(B, labels)
        hit = np.array([family(x) for x in labels])
        assert np.all(w[hit] == 0) and np.array_equal(w[~hit], full[~hit])
    w = dict(zip(labels, full))
    assert w[Label(2, 0, 0)] == pytest.approx(0.05 * w[Label(2, 2, 0)])
    assert w[Label(3, 3, 2)] / w[Label(3, 3, 0)] == pytest.approx(10 / 1.5)
    assert Prior(scale={"221": 0.5}).widths(B, [Label(2, 2, 1)])[0] == pytest.approx(0.5 * w[Label(2, 2, 1)])
    assert np.all(Prior().widths(Binary(1.0, 0.3, 0.3), [Label(3, m, 0) for m in (1, 3)]) == 0)  # symmetry


def test_ps_prior():
    ps, pn1 = Prior(prior_type="ps"), Prior()
    odd = [Label(l, m, 0) for l in range(2, 8) for m in range(1, l + 1, 2)]
    assert np.all(ps.widths(Binary(1.0, 0.3, 0.3), odd) == 0)  # symmetry: odd m vanishes at q = 1, chi1 = chi2
    assert np.all(ps.widths(Binary(1.0, 0.6, -0.3), odd) > 0)  # but not with unequal spins
    # 41 is resolved but worse than PN on held-out runs: it falls back to the 1PN law exactly
    assert ps.widths(B, [Label(4, 1, 0)])[0] == pytest.approx(pn1.widths(B, [Label(4, 1, 0)])[0])
    from mqnm import pn
    from mqnm.prior import _ps_table
    row = _ps_table(ps.ps_table)["44"]
    c, s = pn.leading_order_basis(4, 4, B)
    assert ps.widths(B, [Label(4, 4, 0)])[0] == pytest.approx(ps.sigma_220(B) * row["f"] * np.hypot(row["a"] * c, row["b"] * s))


def test_jaxqualin_prior():
    from jaxqualin.data import make_hyper_fit_functions, make_interpolators
    from mqnm.prior import _HYPERFIT_PATH, _INTERPOLATION_PATH, JAXQUALIN_MODES
    jq, pn1, labels = Prior(prior_type="jaxqualin"), Prior(), mode_set()
    w_jq, w_pn = jq.widths(B, labels), pn1.widths(B, labels)
    fits, interp = make_hyper_fit_functions(_HYPERFIT_PATH), make_interpolators(_INTERPOLATION_PATH)
    q, c1, c2 = B.q, B.chi1, B.chi2
    x = (q / (1 + q) ** 2, (q * c1 + c2) / (1 + q), (q * c1 - c2) / (1 + q))  # jaxqualin's (eta, chi_p, chi_m)
    for i, lab in enumerate(labels):
        if (lab.l, lab.m, lab.n) in JAXQUALIN_MODES and (lab.l, lab.m, lab.n) != (2, 2, 0):
            key = f"{lab.l}.{lab.m}.{lab.n}"
            f, s = fits[key]["A"](*x), interp[key]["A"](*x)
            if 2 * abs(f - s) / (f + s) > 0.15:  # fit and interpolant disagree: the bare 1PN ratio |w_lm|
                ratio = pn1.w(lab.l, lab.m, B)
            else:
                ratio = abs(f / fits["2.2.0"]["A"](*x))
            assert w_jq[i] == pytest.approx(ratio * pn1.sigma_220(B) * (jq.mirror_factor(B) if lab.mirror else 1))
        elif lab.m != 0:  # no fit: exactly the 1PN width (with f and e_OT)
            assert w_jq[i] == w_pn[i], lab
    with pytest.raises(ValueError):
        Prior(prior_type="jaxqaulin")


@pytest.mark.parametrize("prior", ["pn", "ps", "jaxqualin"])
def test_forecast_each_prior(prior):
    from mqnm import forecast
    fc = forecast(B, "ET-D", prior=prior)
    assert np.all(np.isfinite(fc.widths)) and np.all(fc.widths >= 0)


def _brute_lambda(G, N, P, j):
    """sigma_X^2 / delta^2 - 1 from the explicit posterior covariance."""
    J = G.shape[1] // 2
    Sig = np.linalg.inv(np.linalg.inv(P) + G.T @ np.linalg.solve(N, G))
    idx = [j, J + j]
    return np.sort(np.linalg.eigvals(np.linalg.solve(Sig[np.ix_(idx, idx)], P[np.ix_(idx, idx)])).real - 1)


def test_contractions_against_explicit_posterior():
    rng = np.random.default_rng(1)
    J, n = 5, 40
    G = rng.standard_normal((n, 2 * J)) @ np.diag(np.r_[np.ones(J), np.ones(J)] * 0.3)
    A = rng.standard_normal((n, n))
    N = A @ A.T / n + np.eye(n)
    w = np.array([3.0, 1.0, 0.3, 0.1, 2.0])
    P = 0.5 * np.diag(np.r_[w, w] ** 2)
    lam = np.sort(detection.contractions(detection.problem(G, N, P)), axis=1)
    for j in range(J):
        assert np.allclose(lam[j], _brute_lambda(G, N, P, j), rtol=1e-8)
    assert not np.allclose(lam[0], _brute_lambda(G, N, 2 * P, 0), rtol=1e-3)  # control


def test_readings_closed_forms():
    s = np.array([4.0, 2.5])  # one mode alone: lambda = alpha^2 s^2
    pb = detection.problem(np.diag(s)[:, :2], np.eye(2), 0.5 * np.eye(2) * 2)
    lam = detection.contractions(pb, 0.7)[0]
    assert np.allclose(np.sort(lam), np.sort((0.7 * s) ** 2))
    assert detection.expected_lnB(lam) == pytest.approx(detection.pair_lnB(0.7 * s)[0])
    # Savage-Dickey: E[ln B] = E[sum C_j^2/delta_j^2] - I (nats), with E[C_j^2/delta_j^2] = lambda_j / 2
    assert detection.expected_lnB(lam) == pytest.approx(lam.sum() / 2 - detection.info_bits(lam) * np.log(2))
    assert detection.p_exclude(np.array([2.0, 2.0])) == pytest.approx(np.exp(-detection.ZETA_3SIGMA / 2.0))


def test_detector_files(tmp_path):
    f = np.geomspace(1, 1e4, 200)
    asd = 1e-23 * (1 + (10 / f) ** 4)
    np.savetxt(tmp_path / "a.txt", np.c_[f, asd], header="f_low: 5\nrotations: 0, 120", comments="# ")
    np.savetxt(tmp_path / "p.txt", np.c_[f, asd ** 2], header="quantity: psd\nf_low: 5", comments="# ")
    a, p = read(tmp_path / "a.txt"), read(tmp_path / "p.txt")
    assert len(a) == 2 and a[1].rotation == 120 and a[0].f_low == 5
    assert np.allclose(a[0].psd(f), p[0].psd(f), rtol=1e-12)
    assert {"ET-D", "A+", "CE-40km", "LISA"} <= set(available())
    assert len(network("ET-D")) == 3


def test_population_counting():
    from scipy.stats import poisson
    from mqnm import population as P
    for lam in (0.03, 1.7, 42.0):  # one draw: the mixture is a Poisson
        assert P.mixture_quantiles([lam]) == [float(poisson.ppf(q, lam)) for q in (0.05, 0.5, 0.95)]
    rho = np.array([10.0, np.nan, 0.5])
    ent = np.array([[3.0, 10.0, 11.0], [1.0, 2.0, 3.0], [np.inf] * 3])
    assert P.n_detected(rho, ent).tolist() == [2, 0, 0]  # at its own rho; retrograde and silent events count 0


def test_sxs_strain_ends_at_last_sample(tmp_path, monkeypatch):
    import sys
    from dataclasses import replace
    from types import SimpleNamespace
    from mqnm import Settings, injection

    def interpolate(t):
        np.testing.assert_array_equal(t, [4.0, 4.375, 4.75, 5.125])
        return SimpleNamespace(index=h.index, data=np.ones((len(t), 1)))

    h = SimpleNamespace(t=np.array([2.0, 4.0, 5.125]), data=np.array([[0.0], [1.0], [0.2]]),
                        index=lambda l, m: 0, interpolate=interpolate)
    md = dict(remnant_mass=0.75, remnant_dimensionless_spin=[0, 0, 0.7], reference_mass_ratio=2.0,
              reference_dimensionless_spin1=[0, 0, 0], reference_dimensionless_spin2=[0, 0, 0])
    monkeypatch.setitem(sys.modules, "sxs", SimpleNamespace(Simulations=SimpleNamespace(load=lambda **kw: None),
                        load=lambda *a, **kw: SimpleNamespace(h=h, metadata=md)))
    strain = injection.sxs_strain(202, tmp_path, l_max=2, dt=0.5, t_end=3.0)
    assert strain.t[-1] == 1.5
    st = Settings(t0=0.5, duration=2.0, dt=0.5, l_max=2, n_max=0, rho_window=(0.5, 2.0, 0.5))
    with pytest.warns(UserWarning, match="0202"):
        run = injection.inject(strain, settings=st, seed=1)
    ref = injection.inject(strain, settings=replace(st, duration=1.5), seed=1)
    assert run["n_samples"] == 3 and run["rho1"] == ref["rho1"]
    np.testing.assert_array_equal(run["noise_mean"], ref["noise_mean"])
    with pytest.raises(ValueError, match="window"):
        injection.inject(strain, settings=replace(st, t0=2.0))


def test_injection_readings():
    """Realized ln B: the exact noise average equals the mean over many noise draws, and prior draws give E[z^2] =
    sum lambda (z^2 = 2 ln B + sum ln(1 + lambda))."""
    from mqnm.injection import Readings, cdf_lnB
    rng = np.random.default_rng(3)
    G, N = rng.standard_normal((40, 8)), np.eye(40) * 2.0
    p = np.array([1.0, 0.3, 0.05, 2.0] * 2)
    pb = detection.problem(G, N, np.diag(p ** 2))
    R = Readings(pb, 1.0)
    c = rng.standard_normal(len(pb.s))
    draws = R.lnB(c[None, :] + rng.standard_normal((200000, len(pb.s))))
    exact = R.lnB(c)[0] + 0.5 * R.noise_z2
    assert np.allclose(draws.mean(0), exact, rtol=0, atol=0.02 * np.abs(exact).max())
    theta = p * rng.standard_normal((100000, 8))
    y = (theta @ G.T + np.sqrt(2.0) * rng.standard_normal((100000, 40))) / np.sqrt(2.0)
    lb = R.lnB(y @ pb.U)
    z2 = 2 * lb + np.sum(np.log1p(R.lam), axis=1)
    assert np.allclose(z2.mean(0), R.lam.sum(1), rtol=0.03)
    pit = cdf_lnB(R.lam, lb[:2000].T)
    assert np.all(np.abs(np.nanmean(pit, axis=1) - 0.5) < 0.03)


def test_channel_shares():
    """Each channel's mode shares sum to 1, and so do the pair averages; the loudest pair of an equal-mass source is
    mostly 220 and 221. Control: shares of a random orthonormal basis that is not W sum to 1 as well, so the test also
    checks the 220/221 content, which a wrong basis would not give."""
    from mqnm.forecast import Settings, channels
    from mqnm.source import Binary
    ch = channels(Binary(1.0), "ET-D", settings=Settings(l_max=3, n_max=1), rho=300.0)
    _, single = ch.detected(pairs=False)
    assert np.allclose(single.sum(axis=1), 1.0, atol=1e-12)
    snr, pairs = ch.detected()
    assert ch.n_pairs >= 1 and np.allclose(pairs.sum(axis=1), 1.0, atol=1e-12)
    names = [str(x) for x in ch.labels]
    assert pairs[0, names.index("220")] + pairs[0, names.index("221")] > 0.9
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(ch.shares.shape[1] * 2,) * 2))
    wrong = q[0, :len(names)] ** 2 + q[0, len(names):] ** 2
    assert wrong[names.index("220")] + wrong[names.index("221")] < 0.9


def test_qnm_sequences_saved_and_reused(tmp_path, monkeypatch):
    """A spin sequence qnm had to compute is saved, and a fresh load gives the same frequencies bit for bit.
    Control: with the saving switched off, nothing is written."""
    import qnm
    from qnm.cached import mode_pickle_path
    from mqnm import spectrum
    monkeypatch.setattr(qnm.cached, "get_cachedir", lambda: tmp_path)
    monkeypatch.setattr(qnm.modes_cache, "seq_dict", {})
    key = (3, -2, 1)                                    # a mirror's sequence: m < 0
    path = mode_pickle_path(-2, *key)
    assert path.is_relative_to(tmp_path) and not path.exists()
    computed = spectrum._sequence(*key)(a=0.7)[0]
    assert path.exists()
    monkeypatch.setattr(qnm.modes_cache, "seq_dict", {})
    assert spectrum._sequence(*key)(a=0.7)[0] == computed  # loaded from disk, same root
    path.unlink()                                          # control
    monkeypatch.setattr(qnm.modes_cache, "seq_dict", {})
    monkeypatch.setattr(spectrum, "write_mode", lambda *a, **k: None)
    spectrum._sequence(*key)
    assert not path.exists()


def test_blas_threads_limited(monkeypatch):
    """limit_blas_threads caps every loaded OpenBLAS; control: a user's OPENBLAS_NUM_THREADS is left alone."""
    from mqnm import _threads
    before = _threads.blas_threads()
    if not before:
        pytest.skip("no OpenBLAS loaded")
    try:
        assert _threads.limit_blas_threads(1) == [1] * len(before)
        assert 1 <= _threads.available_cpus() <= (os.cpu_count() or 1)
        _threads._openblas_libs()[0][0](max(before))      # raise one again, then the control
        monkeypatch.setenv("OPENBLAS_NUM_THREADS", "64")
        assert _threads.limit_blas_threads()[0] == max(before)
    finally:
        for set_, _ in _threads._openblas_libs():
            set_(max(before))


def test_pennstate_alias_warns():
    from mqnm import prior
    with pytest.warns(DeprecationWarning):
        assert prior.get("pennstate").prior_type == "ps"
    with pytest.warns(DeprecationWarning):
        assert Prior(prior_type="pennstate").prior_type == "ps"
    with pytest.raises(ValueError):
        Prior(prior_type="penn")
