"""Generate the interactive full halo model alignment example."""

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pyccl as ccl
from halo_geometry import centers, radii
from interactive_halos import galaxy_data, halo_figure
from plotly.subplots import make_subplots

from plima import halo_pk_components, ia_pk, make_ccl_ia_tracer, style
from plima.backends.halo import halo_central_response

CENTRAL_MAX = 5.0
SATELLITE_MAX = 0.01
B = -2.0

central_grid = np.linspace(0, CENTRAL_MAX, 51)
satellite_grid = np.linspace(0, SATELLITE_MAX, 41)

cosmo = ccl.CosmologyVanillaLCDM()
k = np.geomspace(1e-3, 1e2, 128)
z = np.linspace(0, 3, 24)
ell = np.geomspace(10, 5000, 100)

z_source = np.linspace(0, 3, 256)
nz = (z_source / 0.3)**2 * np.exp(-z_source / 0.3)
nz /= np.trapezoid(nz, z_source)

wl = ccl.WeakLensingTracer(cosmo, dndz=(z_source, nz))
ia = make_ccl_ia_tracer(cosmo, z_source, nz)

mass_def = ccl.halos.MassDef.create_instance("200m")
concentration = ccl.halos.ConcentrationDuffy08(mass_def=mass_def)
hmc = ccl.halos.HMCalculator(
    mass_function=ccl.halos.MassFuncTinker10(mass_def=mass_def),
    halo_bias=ccl.halos.HaloBiasTinker10(mass_def=mass_def),
    mass_def=mass_def,
)

options = dict(
    k=k,
    z=z,
    b=B,
    mass_def=mass_def,
    hmc=hmc,
    concentration=concentration,
    use_linear_2h=True,
)


def project(power, *, ii=False):
    """Project a PLIMA spectrum using intrinsic-only IA tracers."""
    return ccl.angular_cl(
        cosmo, ia if ii else wl, ia, ell,
        p_of_k_a=power,
        limber_integration_method="spline",
    )


gg = ccl.angular_cl(
    cosmo, wl, wl, ell, limber_integration_method="spline",
)

gi_s = np.zeros((satellite_grid.size, ell.size))
ii_ss = np.zeros_like(gi_s)
ii_cs = np.zeros_like(gi_s)

# Evaluate each satellite amplitude separately: the CCL cap
# makes global linear/quadratic satellite scaling inexact.
for i, amplitude in enumerate(satellite_grid[1:], start=1):
    print(f"Satellite amplitude {i}/{len(satellite_grid) - 1}: "
          f"{amplitude:.5f}", flush=True)

    pk = halo_pk_components(
        cosmo, a_ia=1.0, a1h=amplitude, **options,
    )

    if i == 1:
        gi_c = project(pk["gi_2h_c"])
        ii_cc = project(pk["ii_2h_cc"], ii=True)

    gi_s[i] = project(pk["gi_1h_s"] + pk["gi_2h_s"])
    ii_ss[i] = project(pk["ii_1h_ss"] + pk["ii_2h_ss"], ii=True)
    ii_cs[i] = project(pk["ii_2h_cs"], ii=True)

# Compare the assembled spectra against the full public PLIMA call.
a_test, i_test = 2.0, 12
direct = ia_pk(
    cosmo, "halo",
    a_ia=a_test,
    a1h=satellite_grid[i_test],
    prescription="full",
    **options,
)

for expected, actual in (
    (
        project(direct["matter_intrinsic"]),
        a_test * gi_c + gi_s[i_test],
    ),
    (
        project(direct["intrinsic_intrinsic"], ii=True),
        a_test**2 * ii_cc + 2 * a_test * ii_cs[i_test] + ii_ss[i_test],
    ),
):
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(
        actual, expected, rtol=2e-3, atol=2e-5 * scale,
    )

print("Full halo component reconstruction: PASS", flush=True)

# Fixed ranges across the whole slider grid.
a = central_grid[:, None, None]
central = 2 * a * gi_c + a**2 * ii_cc
satellite = 2 * gi_s + ii_ss
mixed = 2 * a * ii_cs
delta = central + satellite + mixed
totals = gg + delta

if not np.all(np.isfinite(totals)) or np.any(gg <= 0):
    raise ValueError("Non-finite spectra or nonpositive pure shear.")

residuals = 100 * delta / gg
lo, hi = min(0.0, residuals.min()), max(0.0, residuals.max())
pad = max(1.0, 0.06 * (hi - lo))

fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True,
    row_heights=[0.70, 0.30], vertical_spacing=0.06,
)

for name, color, dash, values in (
    ("Pure shear", style.BLUE, "dash", gg),
    ("Shear + IA", style.PURPLE, "solid", gg),
):
    fig.add_trace(
        go.Scatter(
            x=ell, y=values.tolist(), name=name, mode="lines",
            line=dict(color=color, width=3, dash=dash),
        ),
        row=1, col=1,
    )

fig.add_trace(
    go.Scatter(
        x=ell, y=np.zeros_like(ell).tolist(),
        mode="lines", showlegend=False,
        customdata=np.zeros((ell.size, 3)).tolist(),
        hovertemplate=(
            "Total: %{y:.2f}%<br>"
            "Central: %{customdata[0]:.2f}%<br>"
            "Satellite: %{customdata[1]:.2f}%<br>"
            "Mixed: %{customdata[2]:.2f}%<extra></extra>"
        ),
        line=dict(color=style.PURPLE, width=3),
    ),
    row=2, col=1,
)

fig.update_layout(
    template="simple_white",
    height=365,
    font=dict(family="Arial, sans-serif", size=13),
    margin=dict(l=72, r=12, t=34, b=42),
    legend=dict(
        orientation="h", x=0.5, xanchor="center", y=1.02,
        yanchor="bottom",
    ),
    dragmode=False,
)

fig.update_xaxes(type="log", showgrid=False, mirror=True, ticks="inside")
fig.update_yaxes(showgrid=False, mirror=True, ticks="inside")

minimum = min(totals.min(), gg.min())
maximum = max(totals.max(), gg.max())

# Do not hide negative model predictions if a slider state produces them.
if minimum > 0:
    yaxis = dict(
        type="log", exponentformat="power", showexponent="all",
        dtick=1, range=[np.log10(minimum) - 0.12, np.log10(maximum) + 0.12],
    )
else:
    extent = maximum - minimum
    yaxis = dict(
        type="linear", tickformat=".1e",
        range=[minimum - 0.05 * extent, maximum + 0.05 * extent],
    )
    print("Using a linear C_l axis: a prediction is nonpositive.")

fig.update_yaxes(title_text="Cℓ", row=1, col=1, **yaxis)
fig.update_yaxes(
    title_text="ΔCℓ / GG [%]", range=[lo - pad, hi + pad],
    row=2, col=1,
)
fig.update_xaxes(title_text="ℓ", row=2, col=1)
fig.add_hline(
    y=0, line_color="gray", line_dash="dot", line_width=1,
    row=2, col=1,
)

# Same fixed galaxies as the existing illustration, with different
# orientation distributions controlled by the physical parameters.
galaxies = galaxy_data()
response = abs(halo_central_response(cosmo, [1 / 1.5])[0])
profile = ccl.halos.SatelliteShearHOD(
    mass_def=mass_def, concentration=concentration, a1h=0.0, b=B,
)
centers = np.asarray(centers)

for galaxy in galaxies:
    major, minor, _ = galaxy["axes"]
    edge_ellipticity = (major - minor) / (major + minor)

    if galaxy["group"] == 0:
        galaxy["target"] = [1.0, 0.0, 0.0]
        galaxy["coherence"] = float(response / edge_ellipticity)
    else:
        offsets = np.asarray(galaxy["position"]) - centers
        distances = np.linalg.norm(offsets, axis=1)
        index = np.argmin(distances)
        r = distances[index]

        galaxy["target"] = (offsets[index] / r).tolist()

        values = []
        for amplitude in satellite_grid:
            profile.update_parameters(a1h=float(amplitude))
            gamma = profile.gamma_I(
                np.array([r]), np.array([radii[index]]),
            ).item()
            values.append(float(np.clip(gamma / edge_ellipticity, 0, 1)))

        galaxy["coherence"] = values

halos = halo_figure()
halos.update_layout(height=310)

config = dict(displayModeBar=False, responsive=True, staticPlot=False)

halo_html = halos.to_html(
    full_html=False, include_plotlyjs=True, div_id="halo-plot",
    config=config, post_script="window.halosReady = true;",
)

spectra_html = fig.to_html(
    full_html=False, include_plotlyjs=False, div_id="spectra-plot",
    config=config, post_script="window.spectraReady = true;",
)

data = dict(
    galaxies=galaxies,
    gg=gg.tolist(),
    gi_c=gi_c.tolist(),
    ii_cc=ii_cc.tolist(),
    gi_s=gi_s.tolist(),
    ii_ss=ii_ss.tolist(),
    ii_cs=ii_cs.tolist(),
)

renderer = Path(__file__).with_name("halo_renderer.js").read_text()

html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body {{ margin: 0; font: 14px Arial, sans-serif; background: white; }}
.halos {{ max-width: 660px; margin: auto; }}
.controls, .spectra {{ max-width: 540px; margin: auto; }}
.controls {{ padding: 0 16px; box-sizing: border-box; }}
.control {{ display: grid; grid-template-columns: 1fr 5rem; gap: 4px;
            margin: 3px 0 8px; }}
.control input {{ grid-column: 1 / 3; width: 100%; margin: 0;
                  accent-color: {style.PURPLE}; }}
.control output {{ text-align: right; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
<div class="halos">{halo_html}</div>
<div class="controls">
  <div class="control">
    <label for="central">Central amplitude A<sub>IA</sub></label>
    <output id="central-value">0.0</output>
    <input id="central" type="range" min="0" max="5" step="0.1"
           value="0" disabled>
  </div>
  <div class="control">
    <label for="satellite">Satellite amplitude a<sub>1h</sub></label>
    <output id="satellite-value">0.00000</output>
    <input id="satellite" type="range" min="0" max="0.01"
           step="0.00025" value="0" disabled>
  </div>
</div>
<div class="spectra">{spectra_html}</div>
<script>
const data = {json.dumps(data, allow_nan=False)};
{renderer}
</script>
</body>
</html>
"""
output = (
    Path(__file__).resolve().parents[1] / "_static" / "interactive"
    / "alignment.html"
)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(html, encoding="utf-8")
print(f"Saved interactive figure to {output}")
