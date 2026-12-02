"""Browser version of mre_phantom_app.m.  Run with:  streamlit run app.py"""
import time

import matplotlib.pyplot as plt
import streamlit as st

from mrephantom import axisym, plots

st.set_page_config(page_title="Axisymmetric MRE phantom", layout="wide")
c0 = axisym.defaults()
ss = st.session_state

# Control defaults in display units (kPa, mm), as in the MATLAB GUI.
DEFAULTS = dict(f0=c0.f0, Gp=c0.Gp / 1000, Gpp=c0.Gpp / 1000, rho=c0.rho,
                diameter=2 * c0.radius * 1000, height=c0.height * 1000,
                source=2 * c0.sourceRadius * 1000, pressure=c0.pressure,
                model=c0.model, excitation=c0.excitation, cycles=c0.burstCycles,
                view=axisym.COMPONENTS[0], topColor="Axial u_z", depth=30.0,
                time_pct=0.0, colorLimit=0.0, arrowGain=1.0, fps=240.0,
                sampling=axisym.SAMPLING_MODES[0], playing=False, frame_time=0.0)
for k, v in DEFAULTS.items():
    ss.setdefault(k, v)


def read_controls() -> axisym.Config:
    return c0.with_(f0=float(ss.f0), Gp=1000 * ss.Gp, Gpp=1000 * ss.Gpp, rho=float(ss.rho),
                    radius=ss.diameter / 2000, height=ss.height / 1000,
                    sourceRadius=ss.source / 2000, pressure=float(ss.pressure),
                    model=ss.model, excitation=ss.excitation, burstCycles=float(ss.cycles))


def physical(c: axisym.Config):
    """Inputs that require a new solve (nr/nz may be raised by simulate)."""
    return {k: v for k, v in c.as_dict().items() if k not in ("nr", "nz")}


def compute():
    c = read_controls()
    if not c.sourceRadius < c.radius:
        ss.error = "Make the phantom wider than the driver."
        return
    bar = st.progress(0.0, text="Computing circular-source wave field...")
    try:
        s = axisym.simulate(c, progress=lambda j, n: bar.progress(
            j / n, text=f"Computing frequency {j} / {n}..."))
    except (ValueError, AssertionError) as e:
        ss.error = f"Calculation failed: {e}"
        return
    finally:
        bar.empty()
    ss.sim, ss.error, ss.playing = s, None, False
    ss.time_pct, ss.frame_time = 0.0, 0.0
    ss.depth = min(ss.depth, c.height * 1000)
    ss.download = None


def set_target_loss():
    try:
        Gpp = axisym.loss_for_return(read_controls(), 0.01)
        if Gpp / 1000 > 100:
            raise ValueError("Required loss modulus is outside the control range. Increase the phantom size.")
        ss.Gpp = Gpp / 1000
        ss.error = None
    except (ValueError, AssertionError) as e:
        ss.error = str(e)


def stop_playing():
    if ss.playing:
        ss.playing = False
        q = axisym.recording(ss.sim, ss.fps, ss.sampling, 0)
        ss.time_pct = min(100.0, 100 * ss.frame_time / q.duration)


def toggle_play():
    if ss.playing:
        stop_playing()
    else:
        ss.playing = True


def reset_time():
    stop_playing()
    ss.time_pct = 0.0


if "sim" not in ss:
    ss.error = None
    compute()
    if "sim" not in ss:
        st.error(ss.error)
        st.stop()

# ----------------------------------------------------------------- controls
with st.sidebar:
    st.subheader("Homogeneous cylindrical phantom")
    st.number_input("Central frequency (Hz)", 10.0, 200.0, key="f0", on_change=stop_playing)
    st.number_input("Storage / shear G' (kPa)", 0.1, 100.0, key="Gp", format="%.3f", on_change=stop_playing)
    st.number_input("Loss modulus G'' (kPa)", 0.001, 100.0, key="Gpp", format="%.4f", on_change=stop_playing)
    st.number_input("Density (kg/m³)", 500.0, 2000.0, key="rho", on_change=stop_playing)
    st.number_input("Phantom diameter (mm)", 20.0, 600.0, key="diameter", on_change=stop_playing)
    st.number_input("Phantom height (mm)", 10.0, 400.0, key="height", on_change=stop_playing)
    st.number_input("Circular driver diameter (mm)", 5.0, 300.0, key="source", on_change=stop_playing)
    st.number_input("Center pressure (Pa)", 0.001, 10000.0, key="pressure", on_change=stop_playing)
    st.selectbox("Frequency dependence", axisym.MODELS, key="model", on_change=stop_playing)
    st.selectbox("Excitation", axisym.EXCITATIONS, key="excitation", on_change=stop_playing)
    st.number_input("Burst length (central cycles)", 1.0, 12.0, key="cycles", on_change=stop_playing)
    st.button("Update fields", type="primary", on_click=stop_playing, key="update_btn",
              use_container_width=True)
    st.button("Set G'' for 1% shear return estimate", on_click=set_target_loss,
              use_container_width=True)
    metrics, boundary = plots.metrics_text(read_controls())
    st.code(metrics, language=None)
    st.code(boundary, language=None)

if ss.get("update_btn"):
    compute()

S = ss.sim
dirty = physical(read_controls()) != physical(S.config)

# ----------------------------------------------------------- display panel
cols = st.columns(4)
cols[0].selectbox("Displacement field", axisym.COMPONENTS, key="view")
cols[1].selectbox("Top-view color", ("Axial u_z", "Radial u_r"), key="topColor")
cols[2].number_input("Top-view depth (mm)", 0.0, float(S.config.height * 1000), key="depth")
cols[3].number_input("Color limit (µm; 0 = auto)", 0.0, 100000.0, key="colorLimit", format="%.4f")
cols = st.columns([1, 1, 1, 3, 1])
cols[0].number_input("Arrow display gain", 0.1, 20.0, key="arrowGain")
cols[1].number_input("Recording rate (fps)", 1.0, 240.0, key="fps", on_change=reset_time)
cols[2].selectbox("Time sampling", axisym.SAMPLING_MODES, key="sampling", on_change=reset_time)
cols[3].slider("Phase / record position (%)", 0.0, 100.0, key="time_pct", on_change=stop_playing,
               disabled=ss.playing)
cols[4].button("Pause" if ss.playing else "Play", on_click=toggle_play, disabled=dirty,
               use_container_width=True)

if ss.error:
    st.error(ss.error)
elif dirty:
    st.warning("Parameters changed. Click **Update fields**; displayed maps still show the previous calculation.")
else:
    st.caption(f"Ready | {S.frequency.size} frequencies | {S.config.excitation}. "
               "Depth and phase update immediately.")


def view_settings(t):
    return plots.ViewSettings(time=t, depth_mm=ss.depth, component=ss.view, topColor=ss.topColor,
                              colorLimit_um=ss.colorLimit, arrowGain=ss.arrowGain, fps=ss.fps,
                              samplingMode=ss.sampling)


field_slot = st.empty()
note_slot = st.empty()


def draw(t):
    fig, q = plots.render_fields(S, view_settings(t))
    field_slot.pyplot(fig, clear_figure=True)
    plt.close(fig)
    (note_slot.warning if q.aliasRisk else note_slot.info)(plots.note_text(q))
    return q


q0 = axisym.recording(S, ss.fps, ss.sampling, 0)
q = draw(ss.time_pct / 100 * q0.duration)
ss.frame_time = q.time

readout = plots.render_readouts(S)
st.pyplot(readout, clear_figure=True)
plt.close(readout)

# -------------------------------------------------------------------- save
c1, c2 = st.columns([1, 4])
if c1.button("Prepare download", disabled=dirty or ss.playing):
    ss.download = plots.export_zip(S, view_settings(ss.frame_time))
if ss.get("download"):
    c2.download_button("Download simulation.mat + panels (.zip)", ss.download[1],
                       file_name=ss.download[0], mime="application/zip")

# -------------------------------------------------------------------- play
# Slowed playback; any widget interaction reruns the script and ends the loop.
if ss.playing and not dirty:
    t = ss.frame_time
    while True:
        q = axisym.recording(S, ss.fps, ss.sampling, t)
        if q.camera:
            t = float(q.times[(q.index + 1) % q.times.size])
        else:
            step = S.duration / (48 if S.config.excitation == "Harmonic" else 160)
            t = (t + step) % S.duration
        ss.frame_time = t
        draw(t)
        time.sleep(0.03)
