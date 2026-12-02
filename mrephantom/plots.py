"""Matplotlib rendering of the side/top views and readouts (port of the
render/updateMetrics parts of mre_phantom_app.m)."""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.io import savemat  # noqa: E402

from . import axisym  # noqa: E402

CMAP = LinearSegmentedColormap.from_list(
    "mre_bwr", [(0.15, 0.3, 0.8), (1, 1, 1), (0.8, 0.15, 0.15)], N=256)
CMAP.set_bad(alpha=0.0)


@dataclass
class ViewSettings:
    time: float = 0.0              # requested time, s
    depth_mm: float = 30.0
    component: str = "Slow: surface + shear"
    topColor: str = "Axial u_z"    # or "Radial u_r"
    colorLimit_um: float = 0.0     # 0 = auto
    arrowGain: float = 1.0
    fps: float = 240.0
    samplingMode: str = "Camera samples"


def metrics_text(c: axisym.Config) -> tuple[str, str]:
    p = axisym.properties(c)
    m = "\n".join([
        f"At {c.f0:.1f} Hz:",
        f"Shear speed       {float(p.speed):.3f} m/s",
        f"Wavelength        {1000 * float(p.wavelength):.1f} mm",
        f"Attenuation       {float(p.alpha):.3f} Np/m",
        f"                  {float(p.alpha) * 20 / np.log(10) / 100:.3f} dB/cm",
        f"1/e amplitude     {1000 * float(p.decayLength):.1f} mm",
        f"Loss tangent      {float(p.lossTangent):.3f}",
        f"Damping ratio(eq) {float(p.dampingRatio):.3f} ({100 * float(p.dampingRatio):.1f}%)",
        f"Loss angle        {float(p.lossAngle):.2f} deg",
        f"Equivalent eta    {float(p.viscosity):.3f} Pa s",
    ])
    verdict = ("Material shear return estimate <1%." if p.roundTrip <= 0.01
               else "Material alone may NOT suppress wall echoes.")
    b = "\n".join([
        "SIDE/BOTTOM: ideal matched exterior",
        verdict,
        f"Shear round-trip factor: {100 * float(p.roundTrip):.2f}%",
        f"1% target clearance: {1000 * float(p.requiredClearance):.0f} mm "
        f"(current {1000 * p.clearance:.0f})",
        "Plane-wave estimate, not a reflected-field solution; excludes P/Rayleigh returns.",
    ])
    return m, b


def note_text(q) -> str:
    verdict = "CAMERA ALIASING RISK" if q.aliasRisk else "Below camera Nyquist limit"
    return (
        "Smooth zero-rim pressure source (not clamped displacement); radiating fast P motion hidden.\n"
        f"{verdict}: {q.fps:.0f} fps, Nyquist {q.nyquist:.1f} Hz; highest modeled {q.maxFrequency:.1f} Hz; "
        f"{q.samplesPerCentralCycle:.2f} frames / central cycle.\n"
        "Playback is slowed. Camera mode samples displacement only (no optical visibility/exposure model). "
        "Interior slices are simulation/MRE views.\n"
        "Side/bottom: matched exterior, no wall echoes. MRE phase steps are synchronized samples, not camera frames."
    )


def _scales(s, v, view: ViewSettings):
    ar, az = axisym.components(s, view.component)
    weights = np.abs(s.coefficient)
    maxVector = np.max((np.abs(ar) + np.abs(az)) @ weights)
    lim = topLim = view.colorLimit_um
    if lim == 0:
        radialBound = np.abs(ar) @ weights
        axialBound = np.abs(az) @ weights
        lim = max(np.max(radialBound) * 1e6, 0.001)
        bound = axialBound if view.topColor == "Axial u_z" else radialBound
        topLim = max(np.max(axisym.interp_depth(s.z, bound, v.depth)) * 1e6, 0.001)
    c = s.config
    arrow = view.arrowGain * min(c.radius, c.height) * 1000 / 12 / max(maxVector, np.finfo(float).eps)
    return lim, topLim, arrow


def render_fields(s, view: ViewSettings, q=None):
    """Side view and top view figure. Returns (fig, recording)."""
    if q is None:
        q = axisym.recording(s, view.fps, view.samplingMode, view.time)
    t = q.time
    v = axisym.snapshot(s, t, view.depth_mm / 1000, view.component)
    lim, topLim, arrow = _scales(s, v, view)
    c = s.config
    R, H, a = c.radius * 1000, c.height * 1000, c.sourceRadius * 1000

    fig, (axS, axT) = plt.subplots(1, 2, figsize=(13, 6.2), constrained_layout=True)

    # Side view: diametric slice; u_x color, (u_x, u_z) arrows.
    x = v.sideX * 1000
    zz = s.z * 1000
    im = axS.imshow(v.sideHorizontal * 1e6, extent=(x[0], x[-1], zz[-1], zz[0]), origin="upper",
                    cmap=CMAP, vmin=-lim, vmax=lim, aspect="equal", interpolation="bilinear")
    ix = np.arange(0, x.size, max(1, round(x.size / 27)))
    iz = np.arange(1, zz.size, max(1, round(zz.size / 15)))
    X, Z = np.meshgrid(x[ix], zz[iz])
    axS.quiver(X, Z, v.sideHorizontal[np.ix_(iz, ix)] * arrow, v.sideAxial[np.ix_(iz, ix)] * arrow,
               angles="xy", scale_units="xy", scale=1, color="k", width=0.0025)
    axS.plot([-a, a], [0, 0], "k", lw=5)
    axS.axhline(v.depth * 1000, ls="--", color=(0.1, 0.55, 0.2))
    axS.text(R * 0.98, v.depth * 1000, "Top slice", color=(0.1, 0.55, 0.2), ha="right", va="bottom")
    axS.set_xlim(-R, R)
    axS.set_ylim(H, 0)
    axS.set_xlabel("Diameter coordinate x (mm)")
    axS.set_ylabel("Depth z (mm)")
    axS.set_title(f"Slow waves | central side view\n$u_x$ (µm), t = {t * 1000:.1f} ms | {view.samplingMode}")
    fig.colorbar(im, ax=axS, shrink=0.8)

    # Top view at the selected depth.
    n = 2 * s.r.size - 1
    xy = np.linspace(-c.radius, c.radius, n)
    XX, YY = np.meshgrid(xy, xy)
    RR = np.hypot(XX, YY)
    mask = RR <= c.radius
    radial = np.interp(RR, s.r, v.topRadial, right=np.nan)
    axial = np.interp(RR, s.r, v.topAxial, right=np.nan)
    C = axial if view.topColor == "Axial u_z" else radial
    C = np.where(mask, C, np.nan)
    im2 = axT.imshow(C * 1e6, extent=(-R, R, -R, R), origin="lower", cmap=CMAP,
                     vmin=-topLim, vmax=topLim, aspect="equal", interpolation="bilinear")
    ia = np.arange(0, n, max(1, round(n / 16)))
    RRs = np.maximum(RR, np.finfo(float).eps)
    ux = radial * XX / RRs
    uy = radial * YY / RRs
    sel = np.ix_(ia, ia)
    axT.quiver(XX[sel] * 1000, YY[sel] * 1000, np.ma.masked_invalid(ux[sel] * arrow),
               np.ma.masked_invalid(uy[sel] * arrow), angles="xy", scale_units="xy", scale=1,
               color="k", width=0.0025)
    th = np.linspace(0, 2 * np.pi, 181)
    axT.plot(R * np.cos(th), R * np.sin(th), "k")
    axT.plot(a * np.cos(th), a * np.sin(th), "k--")
    axT.set_xlim(-R, R)
    axT.set_ylim(-R, R)
    axT.set_xlabel("x (mm)")
    axT.set_ylabel("y (mm)")
    label = "Axial $u_z$" if view.topColor == "Axial u_z" else "Radial $u_r$"
    axT.set_title(f"Top view | depth {v.depth * 1000:.1f} mm\n{label} (µm); arrows in x-y")
    fig.colorbar(im2, ax=axT, shrink=0.8)
    return fig, q


def render_readouts(s):
    """Drive waveform and intrinsic plane-shear decay curve."""
    c = s.config
    fig, (axD, axA) = plt.subplots(1, 2, figsize=(13, 2.8), constrained_layout=True)
    axD.plot(s.driveTime * 1000, c.pressure * s.drive, lw=1.2)
    axD.set_xlabel("Time (ms)")
    axD.set_ylabel("Pressure (Pa)")
    axD.set_title("Center normal pressure")
    axD.grid(True)
    d = np.linspace(0, max(c.height, c.radius), 200)
    axA.plot(d * 1000, np.exp(-float(s.properties.alpha) * d), lw=1.5)
    axA.set_xlabel("Propagation distance (mm)")
    axA.set_ylabel("Amplitude / initial")
    axA.set_title("Intrinsic plane shear decay at central frequency")
    axA.grid(True)
    return fig


def _ns_to_dict(ns) -> dict:
    out = {}
    for k, val in vars(ns).items():
        if hasattr(val, "__dict__") and not isinstance(val, np.ndarray):
            val = _ns_to_dict(val)
        out[k] = val
    return out


def export_zip(s, view: ViewSettings) -> tuple[str, bytes]:
    """simulation.mat (MATLAB-readable) + panel PNGs, zipped in memory."""
    name = "axisymmetric_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    sim = _ns_to_dict(s)
    sim["config"] = s.config.as_dict()
    q = axisym.recording(s, view.fps, view.samplingMode, view.time)
    viewd = dict(vars(view))
    viewd["time"] = q.time
    viewd["recording"] = _ns_to_dict(q)
    mat = io.BytesIO()
    savemat(mat, {"simulation": sim, "view": viewd}, do_compression=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{name}/simulation.mat", mat.getvalue())
        for fname, fig in (("fields_panel.png", render_fields(s, view, q)[0]),
                           ("readouts_panel.png", render_readouts(s))):
            png = io.BytesIO()
            fig.savefig(png, dpi=130)
            plt.close(fig)
            zf.writestr(f"{name}/{fname}", png.getvalue())
    return name + ".zip", buf.getvalue()
