"""Port of the numerical part of validate_axisym.m (same checks, same tolerances)."""
import numpy as np
import pytest

from mrephantom import axisym


@pytest.fixture(scope="module")
def c():
    return axisym.defaults()


@pytest.fixture(scope="module")
def h(c):
    return axisym.field(c, c.f0)


@pytest.fixture(scope="module")
def sim(c):
    return axisym.simulate(c)


@pytest.fixture(scope="module")
def burst(c):
    return axisym.simulate(c.with_(nr=31, nz=25, excitation="Short multitone burst"))


def test_material_conversions_match_reference_formulas(c):
    p = axisym.properties(c)
    M = (c.Gp + 1j * c.Gpp) / c.rho  # density-normalized modulus
    cs2 = 2 * abs(M) ** 2 / (M.real + abs(M))
    alpha = 2 * np.pi * c.f0 * np.sqrt((abs(M) - M.real) / (2 * abs(M) ** 2))
    assert abs(p.speed ** 2 / cs2 - 1) < 1e-12
    assert abs(p.alpha / alpha - 1) < 1e-12


def test_loss_for_one_percent_return(c):
    ct = c.with_(Gpp=axisym.loss_for_return(c, 0.01))
    assert abs(axisym.properties(ct).roundTrip - 0.01) < 1e-10


def test_loss_for_return_unreachable(c):
    with pytest.raises(ValueError):
        axisym.loss_for_return(c.with_(radius=0.02, sourceRadius=0.015, height=0.005), 0.01)


def test_field_basic_properties(h):
    assert np.all(np.isfinite(h.slowz))
    # Slow display must retain evanescent P displacement (surface polarization).
    assert np.linalg.norm(h.slowz - h.sz) > 1e-3 * np.linalg.norm(h.sz)
    assert h.tractionResidual < 1e-9
    assert np.max(np.abs(h.ur[:, 0])) < 1e-15  # u_r vanishes on the axis


def test_quadrature_refinement(c, h):
    hf = axisym.field(c.with_(refinement=2), c.f0)
    err = (np.linalg.norm(np.hstack([h.ur - hf.ur, h.uz - hf.uz]))
           / np.linalg.norm(np.hstack([hf.ur, hf.uz])))
    assert err < 0.01


def test_integrated_load(c, h):
    load = np.trapezoid(2 * np.pi * h.r * h.surfacePressure, h.r)
    assert abs(load / (np.pi * c.sourceRadius ** 2 * c.pressure / 3) - 1) < 0.02


def test_large_source_profile_and_convergence(c):
    large = c.with_(sourceRadius=0.06, nr=251)
    hl = axisym.field(large, large.f0)
    assert np.max(np.abs(hl.surfacePressure - hl.targetPressure)) / large.pressure < 0.002
    rim = np.argmin(np.abs(hl.r - large.sourceRadius))
    assert abs(hl.surfacePressure[rim]) / large.pressure < 0.002
    hlf = axisym.field(large.with_(refinement=2), large.f0)
    assert np.linalg.norm(hl.slowz - hlf.slowz) / np.linalg.norm(hlf.slowz) < 0.01


@pytest.mark.parametrize("Gp", [1000.0, 20000.0])
def test_modulus_endpoints_finite(c, Gp):
    hh = axisym.field(c.with_(Gp=Gp, Gpp=0.1 * Gp), c.f0)
    assert np.all(np.isfinite(hh.uz))


def test_springpot_matches_inputs_at_f0(c):
    ps = axisym.properties(c.with_(model="Springpot"), c.f0)
    assert abs(ps.G.real - c.Gp) < 1e-8 and abs(-ps.G.imag - c.Gpp) < 1e-8


def test_camera_recording(sim):
    rec = axisym.recording(sim, 200, "Camera samples", 0.008)
    assert abs(rec.time - 0.010) < 1e-12 and not rec.aliasRisk
    assert np.max(np.abs(np.diff(rec.times) - 0.005)) < 1e-12
    rec240 = axisym.recording(sim, 240, "Camera samples", 0.008)
    assert abs(rec240.time - 2 / 240) < 1e-12 and rec240.nyquist == 120
    assert np.max(np.abs(np.diff(rec240.times) - 1 / 240)) < 1e-12
    assert axisym.recording(sim, 120, "Camera samples", 0).aliasRisk
    phase = axisym.recording(sim, 200, "MRE phase steps", 0.008)
    assert abs(phase.time - 0.008) < 1e-12 and not phase.camera


def test_known_alias():
    ts = np.arange(31) / 200  # 120 Hz sampled at 200 fps looks like 80 Hz
    assert np.max(np.abs(np.cos(2 * np.pi * 120 * ts) - np.cos(2 * np.pi * 80 * ts))) < 1e-12


def test_side_view_symmetry(sim):
    v = axisym.snapshot(sim, 0.002, 0.03)
    assert np.max(np.abs(v.sideHorizontal + v.sideHorizontal[:, ::-1])) < 1e-15
    assert np.max(np.abs(v.sideAxial - v.sideAxial[:, ::-1])) < 1e-15
    theta = 0.73
    ur = v.topRadial
    assert np.max(np.abs(np.hypot(ur * np.cos(theta), ur * np.sin(theta)) - np.abs(ur))) < 1e-15


def test_burst(burst):
    assert burst.frequency.size == 80
    vb = axisym.snapshot(burst, 0.12, 0.02)
    assert axisym.recording(burst, 200, "Camera samples", 0.12).aliasRisk
    assert np.all(np.isfinite(vb.sideAxial))
    assert abs(np.max(np.abs(burst.drive)) - 1) < 1e-12


def test_rendering_and_export_smoke(sim):
    from mrephantom import plots
    view = plots.ViewSettings(time=0.004, depth_mm=45, topColor="Radial u_r")
    fig, q = plots.render_fields(sim, view)
    assert q.camera
    plots.render_readouts(sim)
    name, data = plots.export_zip(sim, view)
    assert name.endswith(".zip") and len(data) > 1000
