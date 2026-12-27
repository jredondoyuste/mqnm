# Detector noise curves

One file per detector: two columns, frequency [Hz] and ASD [1/sqrt(Hz)], with the header described in
`mqnm/detectors.py`. Add a detector by dropping a file here or in a directory on `$MQNM_PSD_PATH`.

| file | detector | origin |
|---|---|---|
| `O4.txt` | Advanced LIGO, O4 (high) | gwfast `observing_scenarios_paper/aligo_O4high.txt` |
| `Aplus.txt` | LIGO A+ design (O5) | gwfast `observing_scenarios_paper/AplusDesign.txt` |
| `ET-D.txt` | Einstein Telescope ET-D, one 60-degree interferometer | gwfast `ET-0000A-18.txt` |
| `CE-40km.txt`, `CE-20km.txt` | Cosmic Explorer 40 km, 20 km | gwfast `ce_strain/` |
| `O3.txt` | LIGO O3, harmonic mean $2/(1/S_H + 1/S_L)$ of the GWTC-4 reference PSDs, 20-4096 Hz | Zenodo 10.5281/zenodo.16740128 |
| `O4ab.txt` | LIGO O4a + O4b, the same harmonic mean per month of the GWTC-5 reference PSDs, weighted by days | Zenodo 10.5281/zenodo.19500064 |

gwfast: https://github.com/CosmoStatGW/gwfast (Iacovelli et al., arXiv:2207.02771), downloaded 2026-09-24.
LIGO networks are two co-located interferometers (`rotations: 0, 0`). LISA is analytic (`detectors.lisa_psd`).

## Sampling and PSD patching

The covariance uses the smaller of the strain and analysis Nyquist frequencies.
We reserve the last 20% for the roll-off of an assumed anti-alias low-pass, following
[SciPy's decimation filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.decimate.html)
(order 8 Chebyshev I, 0.05 dB ripple). This sets a band edge only. No filter is applied to the waveform.

| Curve | Strain rate (Hz) | Nyquist (Hz) | Sample spacing | Patch boundaries at that rate (Hz) |
|---|---:|---:|---:|---:|
| O3, O4ab | 16384 | 8192 | 61.04 µs | 20 – 4096 |
| O4 high | 16384 | 8192 | 61.04 µs | 10.21659 – 4995.378 |
| A+ | 16384 | 8192 | 61.04 µs | 10 – 5000 |
| CE 20 km, CE 40 km | 16384 | 8192 | 61.04 µs | 5 – 5000 |
| ET-D | 16384 | 8192 | 61.04 µs | 3 – 6553.6 |
| LISA | 4 | 2 | 0.25 s | 0.0001 – 1 |

[GWOSC O3](https://gwosc.org/O3/O3b/) and [O4](https://gwosc.org/O4/O4b/) supply LIGO strain at 16384 Hz.
We assume the same strain rate for A+, [CE](https://cosmicexplorer.org/sensitivity.html) and
[ET-D](https://apps.et-gw.eu/tds/?view_file=ET-0304B-22_ETSensitivityCurvesUsedForCoBA.pdf).
The ET-D curve extends to 10 kHz, so the 20% Nyquist margin sets its upper patch boundary at 6553.6 Hz.
For LISA we use the
[design telemetry rate and science band](https://lisa-simulation.pages.in2p3.fr/instrument/model/onboard-processing.html).

The lower patch boundary is the larger of `f_low` and the first table frequency. The upper boundary is the
smaller of 80% of Nyquist and the last table frequency (1 Hz for the analytic LISA model).
Before the inverse FFT, frequencies at or outside the boundaries get ten times the maximum PSD
in the closed interval, as in [pyRing](https://git.ligo.org/cbc-testinggr/pyring/-/blob/3b51d552d61be117e910b5a597b3e160d3d11ddb/pyRing/noise.py#L626-724).
See [Siegel, Isi & Farr, Sec. III A](https://arxiv.org/pdf/2410.02704#page=7) for the motivation.
A custom file without a `sample_rate` header uses the analysis Nyquist frequency.

![ET-D strain PSD before and after patching at 3 Hz and 6553.6 Hz, with the upper edge enlarged](../../docs/et-d-psd-patch.png)

The rate limits the PSD bandwidth on any grid. The default numerical step remains 0.1 final masses.
To sample both the forecast and its reference SNR at the detector rate, use the same step in both windows.

```python
from mqnm import Binary, Settings, forecast, network
from mqnm.units import seconds_per_mass

net = network("ET-D")
mass = 68.1  # detector-frame remnant mass in solar masses
dt = 1 / (net[0].sample_rate * seconds_per_mass(mass))
settings = Settings(m_f_det=mass, dt=dt, rho_window=(10, 90, dt))
result = forecast(Binary(1.), net, settings=settings)
```
