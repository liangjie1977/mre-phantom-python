# mre-phantom (Python port)

Python port of the interactive axisymmetric circular-source simulator in
[MengYinMayo/mre-phantom](https://github.com/MengYinMayo/mre-phantom). Runs on
macOS, Linux or Windows without MATLAB. Physics, defaults, conventions and
limits are the same as the MATLAB version; see that repo's README for the
equations and interpretation limits.

## Setup (once)

Install Python 3.9 or newer (macOS Command Line Tools provide 3.9; python.org or `brew install python` give newer versions), then:

```bash
cd mre_phantom_py
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
source .venv/bin/activate
streamlit run app.py
```

The app opens in your browser. Change physical inputs in the sidebar, then
click **Update fields**. Depth, time, colors, arrows and sampling update
immediately. **Play** loops slowed playback; **Prepare download** gives a zip
with `simulation.mat` (readable in MATLAB) and the panel images.

## Tests

```bash
pytest -q
```

These are the numerical checks from `validate_axisym.m` with the same tolerances.

## File map

| Python | MATLAB |
| --- | --- |
| `mrephantom/axisym.py` `Config`/`defaults` | `axisym_defaults.m` |
| `properties` | `axisym_properties.m` |
| `field` | `axisym_field.m` |
| `simulate` | `axisym_simulate.m` |
| `components`, `snapshot` | `axisym_components.m`, `axisym_snapshot.m` |
| `recording` | `axisym_recording.m` (index is 0-based) |
| `loss_for_return` | `axisym_loss_for_return.m` |
| `mrephantom/plots.py`, `app.py` | `mre_phantom_app.m` |
| `tests/test_axisym.py` | `validate_axisym.m` (numerical part) |

Config field names match the MATLAB struct (`Gp`, `Gpp`, `sourceRadius`, …).
Arrays are `[z, r]` and burst fields are `[z, r, frequency]`, as in MATLAB.

Not ported: the older 2D strip demo (`run_mre_demo`, `mre_*.m`) and the
Windows build scripts.
