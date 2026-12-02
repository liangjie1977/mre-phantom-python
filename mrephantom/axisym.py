"""Axisymmetric circular-source MRE forward model (Python port of the MATLAB
axisym_*.m files in MengYinMayo/mre-phantom).

Conventions are identical to the MATLAB code:
  * SI units throughout.
  * Time convention exp(-i*omega*t); passive complex modulus G = G' - i*G''
    with the physical loss modulus G'' > 0.
  * Field arrays are indexed [z, r] (rows = depth, columns = radius) and burst
    simulations stack frequencies on the last axis: [z, r, frequency].
  * Config attribute names match the MATLAB struct fields (Gp, Gpp,
    sourceRadius, burstCycles, ...) so saved .mat files line up.

The material fills z >= 0 (half-space). The displayed cylinder is only an
observation region with an identical matched exterior: no wall reflections.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Callable, Optional

import numpy as np
from scipy.optimize import brentq
from scipy.special import jv

COMPONENTS = ("Slow: surface + shear", "Shear (SV)")  # offered in the GUI
MODELS = ("Kelvin-Voigt", "Springpot")
EXCITATIONS = ("Harmonic", "Short multitone burst")
SAMPLING_MODES = ("Camera samples", "MRE phase steps")


@dataclass(frozen=True)
class Config:
    """Default physical and numerical parameters (axisym_defaults.m)."""
    f0: float = 60.0            # central frequency, Hz
    Gp: float = 3000.0          # storage modulus G' at f0, Pa
    Gpp: float = 300.0          # loss modulus G'' at f0, Pa (positive)
    rho: float = 1000.0         # density, kg/m^3
    bulk: float = 2.25e9        # bulk modulus, Pa (not exposed in the GUI)
    radius: float = 0.125       # observation radius R, m
    height: float = 0.20        # observation height H, m
    sourceRadius: float = 0.015  # driver radius a, m
    pressure: float = 10.0      # center peak pressure p0, Pa
    nr: int = 81
    nz: int = 61
    refinement: float = 1.0
    model: str = "Kelvin-Voigt"
    excitation: str = "Harmonic"
    burstCycles: float = 4.0

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def defaults() -> Config:
    return Config()


# ---------------------------------------------------------------------------
# Material properties (axisym_properties.m)
# ---------------------------------------------------------------------------
def properties(c: Config, f=None) -> SimpleNamespace:
    """Complex modulus, wavenumber and derived metrics at frequency f (Hz).

    f may be a scalar or an array; defaults to c.f0.
    """
    f = np.asarray(c.f0 if f is None else f, dtype=float)
    if c.model == "Kelvin-Voigt":
        G = c.Gp - 1j * c.Gpp * f / c.f0
    elif c.model == "Springpot":
        a = 2 / np.pi * np.arctan(c.Gpp / c.Gp)
        G = c.Gp / np.cos(np.pi * a / 2) * (-1j * f / c.f0) ** a
    else:
        raise ValueError("Unsupported material model")
    G = np.asarray(G, dtype=complex)
    k = 2 * np.pi * f * np.sqrt(c.rho / G)
    p = SimpleNamespace()
    p.G = G
    p.k = k
    p.alpha = k.imag
    p.speed = 2 * np.pi * f / k.real
    p.wavelength = 2 * np.pi / k.real
    p.decayLength = 1 / p.alpha
    p.lossTangent = -G.imag / G.real
    p.dampingRatio = p.lossTangent / 2  # equivalent harmonic, not ring-down
    p.lossAngle = np.degrees(np.arctan(p.lossTangent))
    p.viscosity = -G.imag / (2 * np.pi * f)  # equivalent eta, Pa s
    p.clearance = min(c.height, c.radius - c.sourceRadius)
    p.roundTrip = np.exp(-2 * p.alpha * p.clearance)
    p.requiredClearance = np.log(100) / (2 * p.alpha)  # 1% amplitude
    return p


# ---------------------------------------------------------------------------
# Spectral forward solution (axisym_field.m)
# ---------------------------------------------------------------------------
def field(c: Config, f: float) -> SimpleNamespace:
    """Complex displacement amplitudes for a smooth circular normal load.

    p(r) = p0*(1-(r/a)^2)^2 for r < a, zero outside; zero tangential traction.
    Hankel integrals over the radial wavenumber with nonuniform trapezoids.
    """
    assert c.Gp > 0 and c.Gpp > 0 and f > 0 and c.rho > 0
    assert c.sourceRadius < c.radius, "Source must fit within cylinder."
    assert c.height > 0 and c.sourceRadius > 0 and c.refinement >= 1
    p = properties(c, f)
    G = complex(p.G)
    ks = complex(p.k)
    kp = 2 * np.pi * f * np.sqrt(c.rho / (c.bulk + 4 * G / 3))
    r = np.linspace(0, c.radius, int(c.nr))
    z = np.linspace(0, c.height, int(c.nz))[:, None]

    # Nonuniform quadrature: base grid + fine shear/Rayleigh band + P band.
    kmax = max(120 / c.sourceRadius, 4 * abs(ks)) * c.refinement
    dk = min(np.pi / (8 * max(c.radius, c.height)), max(ks.real / 45, 0.5)) / c.refinement
    base = np.arange(0, kmax + 1e-9 * dk, dk)
    fine_step = max(ks.imag / 8, 1e-12) / c.refinement
    if not (0.65 * ks.real / fine_step + base.size < 100000):
        raise ValueError("Loss is too low for the interactive quadrature limit. "
                         "Increase loss or use a specialized low-loss solver.")
    lo, hi = max(0.0, 0.75 * ks.real), min(kmax, 1.4 * ks.real)
    fine = np.arange(lo, hi + 1e-9 * fine_step, fine_step) if hi >= lo else np.empty(0)
    low = np.linspace(0, max(5 * abs(kp), dk), int(101 * c.refinement))
    k = np.unique(np.concatenate([base, fine, low, [kmax]]))
    if k.size >= 100000:
        raise ValueError("Very low damping needs too many quadrature points. Increase loss modulus.")

    qS = np.sqrt(ks ** 2 - k ** 2)
    qP = np.sqrt(kp ** 2 - k ** 2)
    qS = np.where(qS.imag < 0, -qS, qS)  # decaying branch into the medium
    qP = np.where(qP.imag < 0, -qP, qP)

    # Exact Hankel transform of the load: 16*pi*p0*a^2*J3(ka)/(ka)^3.
    x = k * c.sourceRadius
    shape = np.empty_like(x)
    small = np.abs(x) < 0.01
    shape[small] = 1 - x[small] ** 2 / 16 + x[small] ** 4 / 640
    xs = x[~small]
    shape[~small] = 48 * jv(3, xs) / xs ** 3
    P = (np.pi * c.pressure * c.sourceRadius ** 2 / 3) * shape

    B = ks ** 2 - 2 * k ** 2
    D = B ** 2 + 4 * k ** 2 * qP * qS
    phi = P * B / (G * D)
    psi = 2 * k * qP * P / (G * D)
    ep = np.exp(1j * z * qP)  # [z, k]
    es = np.exp(1j * z * qS)

    # Trapezoid weights for the nonuniform grid, times the Hankel measure.
    wk = np.concatenate([[(k[1] - k[0]) / 2], (k[2:] - k[:-2]) / 2, [(k[-1] - k[-2]) / 2]])
    w = wk * k / (2 * np.pi)
    kr = k[:, None] * r[None, :]
    J0 = jv(0, kr)  # [k, r]
    J1 = jv(1, kr)

    h = SimpleNamespace()
    h.sr = (qS * psi * es * w) @ J1
    h.sz = (1j * k * psi * es * w) @ J0
    h.ur = h.sr + (-k * phi * ep * w) @ J1
    h.uz = h.sz + (1j * qP * phi * ep * w) @ J0
    # Hide radiating P plane waves only; keep evanescent P (needed for the
    # Rayleigh polarization at the surface).
    evanescentP = (k > kp.real).astype(float)
    h.slowr = h.sr + (-k * phi * ep * w * evanescentP) @ J1
    h.slowz = h.sz + (1j * qP * phi * ep * w * evanescentP) @ J0
    h.fastPr = h.ur - h.slowr
    h.fastPz = h.uz - h.slowz
    h.r = r
    h.z = z.ravel()
    h.properties = p
    h.points = k.size
    tx = G * (-2 * k * qP * phi + B * psi)
    tz = -G * (B * phi + 2 * k * qS * psi)
    h.tractionResidual = max(np.max(np.abs(tx)), np.max(np.abs(tz + P))) / np.max(np.abs(P))
    h.surfacePressure = (P * w) @ J0
    h.targetPressure = c.pressure * np.maximum(0, 1 - (r / c.sourceRadius) ** 2) ** 2
    return h


# ---------------------------------------------------------------------------
# Harmonic / burst synthesis (axisym_simulate.m)
# ---------------------------------------------------------------------------
def simulate(c: Config, progress: Optional[Callable[[int, int], None]] = None) -> SimpleNamespace:
    """Cache the frequency-domain fields; time/depth changes need no new solve."""
    s = SimpleNamespace()
    if c.excitation == "Harmonic":
        s.frequency = np.array([float(c.f0)])
        s.coefficient = np.array([1.0 + 0j])
        s.duration = 1 / c.f0
        s.driveTime = np.linspace(0, 1 / c.f0, 129)
        s.drive = np.cos(2 * np.pi * c.f0 * s.driveTime)
    elif c.excitation == "Short multitone burst":
        N = 256
        fs = 8 * c.f0
        t = np.arange(N) / fs
        start = 2 / c.f0
        duration = c.burstCycles / c.f0
        a = (t - start) / duration
        env = np.zeros_like(t)
        inside = (a >= 0) & (a <= 1)
        env[inside] = np.sin(np.pi * a[inside]) ** 2
        drive = env * (np.sin(2 * np.pi * c.f0 * t) + 0.45 * np.sin(2 * np.pi * 1.5 * c.f0 * t)
                       + 0.25 * np.sin(2 * np.pi * 2 * c.f0 * t))
        drive = drive - drive.mean()
        C = np.conj(np.fft.fft(drive)) / N  # conjugate for exp(-i*omega*t)
        f = np.arange(N) * fs / N
        bins = (f > 0) & (f <= 2.5 * c.f0)
        s.frequency = f[bins]
        coef = 2 * C[bins]
        d = np.real(np.exp(-2j * np.pi * np.outer(t, s.frequency)) @ coef)
        peak = np.max(np.abs(d))
        s.coefficient = coef / peak
        s.drive = d / peak
        s.driveTime = t
        s.duration = t[-1]
    else:
        raise ValueError("Unknown excitation")

    # At least eight points per shortest retained shear wavelength.
    pp = properties(c, s.frequency)
    spacing = np.min(pp.wavelength) / 8
    nr = max(int(c.nr), int(np.ceil(c.radius / spacing)) + 1)
    nz = max(int(c.nz), int(np.ceil(c.height / spacing)) + 1)
    if not (nr * nz * s.frequency.size < 6e6):
        raise ValueError("This combination exceeds the interactive memory limit at 8 points/wavelength. "
                         "Reduce the frequency or phantom dimensions.")
    c = c.with_(nr=nr, nz=nz)
    s.config = c
    nf = s.frequency.size
    names = ("ur", "uz", "sr", "sz", "slowr", "slowz")
    for n in names:
        setattr(s, n, np.empty((nz, nr, nf), dtype=complex))
    h = None
    for j, fj in enumerate(s.frequency):
        if progress is not None:
            progress(j + 1, nf)
        h = field(c, float(fj))
        for n in names:
            getattr(s, n)[:, :, j] = getattr(h, n)
    s.r = h.r
    s.z = h.z
    s.properties = properties(c)
    return s


# ---------------------------------------------------------------------------
# Display helpers (axisym_components.m, axisym_snapshot.m)
# ---------------------------------------------------------------------------
def components(s, component: str):
    if component == "Slow: surface + shear":
        return s.slowr, s.slowz
    if component == "Shear (SV)":
        return s.sr, s.sz
    if component == "Total":  # kept for numerical comparison, not in the GUI
        return s.ur, s.uz
    raise ValueError("Unknown field component.")


def interp_depth(z: np.ndarray, M: np.ndarray, depth: float) -> np.ndarray:
    """Linear interpolation of rows of M (indexed by z) at a single depth."""
    j = int(np.clip(np.searchsorted(z, depth, side="right") - 1, 0, z.size - 2))
    t = (depth - z[j]) / (z[j + 1] - z[j])
    return (1 - t) * M[j] + t * M[j + 1]


def snapshot(s, t: float, depth: float, component: str = "Slow: surface + shear") -> SimpleNamespace:
    """Real displacement at time t; depth is interpolated, not rounded."""
    ph = s.coefficient * np.exp(-2j * np.pi * s.frequency * t)
    ur, uz = components(s, component)
    v = SimpleNamespace()
    v.ur = np.real(ur @ ph)
    v.uz = np.real(uz @ ph)
    v.depth = float(min(max(depth, 0.0), s.z[-1]))
    v.topRadial = interp_depth(s.z, v.ur, v.depth)
    v.topAxial = interp_depth(s.z, v.uz, v.depth)
    v.sideX = np.concatenate([-s.r[:0:-1], s.r])
    v.sideHorizontal = np.concatenate([-v.ur[:, :0:-1], v.ur], axis=1)
    v.sideAxial = np.concatenate([v.uz[:, :0:-1], v.uz], axis=1)
    return v


# ---------------------------------------------------------------------------
# Camera / phase-step sampling (axisym_recording.m)
# ---------------------------------------------------------------------------
def _round_half_away(x: float) -> int:
    return int(np.sign(x) * np.floor(abs(x) + 0.5))  # MATLAB round()


def recording(s, fps: float, mode: str, requested_time: float) -> SimpleNamespace:
    """Physical camera sample spacing, independent of playback speed.

    q.index is 0-based (MATLAB's is 1-based); NaN in phase-step mode.
    """
    if not (np.isfinite(fps) and 1 <= fps <= 240):
        raise ValueError("fps must be between 1 and 240")
    q = SimpleNamespace()
    q.camera = mode == "Camera samples"
    q.fps = fps
    q.duration = s.duration
    if q.camera and s.config.excitation == "Harmonic":
        q.duration = max(0.2, 4 / s.config.f0)
    q.times = np.arange(int(np.floor(q.duration * fps)) + 1) / fps
    if q.camera:
        idx = min(max(_round_half_away(requested_time * fps), 0), q.times.size - 1)
        q.index = idx
        q.time = float(q.times[idx])
    else:
        q.index = np.nan
        q.time = float(min(max(requested_time, 0.0), q.duration))
    q.nyquist = fps / 2
    q.maxFrequency = float(np.max(s.frequency))
    q.aliasRisk = q.maxFrequency >= q.nyquist
    q.samplesPerCentralCycle = fps / s.config.f0
    return q


# ---------------------------------------------------------------------------
# Attenuation-to-boundary design estimate (axisym_loss_for_return.m)
# ---------------------------------------------------------------------------
def loss_for_return(c: Config, target: float) -> float:
    """Lowest G'' giving a plane-shear round-trip amplitude factor <= target.

    At fixed G', alpha peaks at G''/G' = sqrt(3), so the root is searched on
    the increasing branch [0, sqrt(3)]. Does not model wall reflections.
    """
    assert 0 < target < 1 and c.radius > c.sourceRadius
    L = min(c.height, c.radius - c.sourceRadius)
    required = -np.log(target) / (2 * L)

    def alpha(ratio):
        return np.imag(2 * np.pi * c.f0 * np.sqrt(c.rho / (c.Gp * (1 - 1j * ratio))))

    if alpha(np.sqrt(3)) < required:
        raise ValueError("The 1% shear-return target needs a larger phantom at this G'' and frequency; "
                         "increasing loss alone cannot reach it.")
    ratio = brentq(lambda q: alpha(q) - required, 0.0, np.sqrt(3), xtol=1e-14, rtol=1e-14)
    return c.Gp * ratio
