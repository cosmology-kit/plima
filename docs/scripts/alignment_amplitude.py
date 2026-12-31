"""Animate the parameters of the NLA redshift power-law model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from matplotlib.animation import FuncAnimation, PillowWriter

from plima import alignment_pk, ia_z_powlaw_amp, style


style.apply()

plt.rcParams.update({
    "xtick.top": False,
    "ytick.right": False,
})

cosmo = ccl.CosmologyVanillaLCDM()

z = np.linspace(0, 3, 200)
z_eval = 1.0
a = 1 / (1 + z_eval)

k = np.geomspace(1e-3, 10, 200)

matter_power = ccl.nonlin_matter_power(cosmo, k, a)[None, :]
growth = np.array([ccl.growth_factor(cosmo, a)])
omega_m = cosmo["Omega_m"]

fiducial = {
    "a_ia": 3.0,
    "eta": 1.5,
    "pivot_redshift": 0.62,
}

ranges = {
    "a_ia": (-5.0, 5.0),
    "eta": (-3.0, 3.0),
    "pivot_redshift": (0.1, 2.5),
}

n_forward = 61
fps = 12.5
dpi = 300

PARAM_LABEL_GAP = 0.15

colors = {
    "a_ia": style.palette[0],
    "eta": style.palette[2],
    "pivot_redshift": style.palette[3],
}
reference_color = "0.7"

# Fiducial predictions.

fid_amp = ia_z_powlaw_amp(z=z, **fiducial)

fid_effective = np.asarray(
    ia_z_powlaw_amp(z=z_eval, **fiducial)
).item()

fid_spectra = alignment_pk(
    matter_power,
    growth,
    omega_m,
    amplitude=fid_effective,
)

fid_gi = -fid_spectra["matter_intrinsic"][0]
fid_ii = fid_spectra["intrinsic_intrinsic"][0]


# Compute the parameter sweeps.

results = {}

for name, (lower, upper) in ranges.items():
    forward = np.linspace(lower, upper, n_forward)

    values = np.concatenate([
        forward,
        forward[-2:0:-1],
    ])

    evolution = []
    effective = []
    gi = []
    ii = []
    parameters = []

    for value in values:
        params = fiducial.copy()
        params[name] = value

        amplitude = ia_z_powlaw_amp(
            z=z, **params,
        )

        amplitude_eval = np.asarray(
            ia_z_powlaw_amp(
                z=z_eval, **params,
            )
        ).item()

        spectra = alignment_pk(
            matter_power,
            growth,
            omega_m,
            amplitude=amplitude_eval,
        )

        evolution.append(amplitude)
        effective.append(amplitude_eval)
        gi.append(-spectra["matter_intrinsic"][0])
        ii.append(spectra["intrinsic_intrinsic"][0])
        parameters.append(params)

    results[name] = {
        "amplitude": np.array(evolution),
        "effective": np.array(effective),
        "gi": np.array(gi),
        "ii": np.array(ii),
        "parameters": parameters,
    }


# Construct the figure.

fig, axes = plt.subplots(
    3, 3,
    figsize=(12, 9),
)

fig.subplots_adjust(
    left=0.23,
    right=0.98,
    bottom=0.06,
    top=0.87,
    wspace=0.42,
    hspace=0.40,
)

fig.suptitle(
    r"NLA: $A_{\rm IA}(z)=A_0"
    r"\left(\frac{1+z}{1+z_{\rm pivot}}\right)^\eta$",
    fontsize=18,
    y=0.98,
)

artists = {}

for row, name in enumerate(ranges):
    color = colors[name]
    result = results[name]

    ax_amp, ax_gi, ax_ii = axes[row]

    # Static fiducial predictions.

    ax_amp.plot(
        z, fid_amp,
        color=reference_color,
        linestyle="--",
        linewidth=1.5,
        label="Fiducial",
    )

    ax_gi.plot(
        k, fid_gi,
        color=reference_color,
        linestyle="--",
        linewidth=1.5,
    )

    ax_ii.plot(
        k, fid_ii,
        color=reference_color,
        linestyle="--",
        linewidth=1.5,
    )

    # Animated predictions.

    line_amp, = ax_amp.plot(
        z,
        result["amplitude"][0],
        color=color,
        label="Varied",
    )

    line_gi, = ax_gi.plot(
        k,
        result["gi"][0],
        color=color,
    )

    line_ii, = ax_ii.plot(
        k,
        result["ii"][0],
        color=color,
    )

    # Independent limits for each row.

    amp_min = min(
        np.min(result["amplitude"]),
        np.min(fid_amp),
        0,
    )

    amp_max = max(
        np.max(result["amplitude"]),
        np.max(fid_amp),
        0,
    )

    amp_padding = 0.08 * (amp_max - amp_min)

    ax_amp.set(
        xlim=(0, 3),
        ylim=(
            amp_min - amp_padding,
            amp_max + amp_padding,
        ),
        xlabel="Redshift",
        ylabel=r"$A_{\rm IA}(z)$",
    )

    ax_amp.axhline(
        0,
        color="0.6",
        linewidth=0.8,
        zorder=0,
    )

    gi_min = min(
        np.min(result["gi"]),
        np.min(fid_gi),
        0,
    )

    gi_max = max(
        np.max(result["gi"]),
        np.max(fid_gi),
        0,
    )

    ii_max = max(
        np.max(result["ii"]),
        np.max(fid_ii),
    )

    style.symlog(
        ax_gi,
        linthresh=0.1,
        numticks=7,
    )

    style.symlog(
        ax_ii,
        linthresh=0.01,
        numticks=7,
    )

    ax_gi.set(
        xlim=(k[0], k[-1]),
        ylim=(1.3 * gi_min, 1.3 * gi_max),
        xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
        ylabel=r"$-P_{\delta I}\ [\mathrm{Mpc}^3]$",
    )

    ax_ii.set(
        xlim=(k[0], k[-1]),
        ylim=(0, 1.3 * ii_max),
        xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
        ylabel=r"$P_{II}\ [\mathrm{Mpc}^3]$",
    )

    ax_gi.axhline(
        0,
        color="0.6",
        linewidth=0.8,
        zorder=0,
    )

    current = {
        "amplitude": line_amp,
        "gi": line_gi,
        "ii": line_ii,
    }

    # Row 2: all curves pass through the fixed pivot.

    if name == "eta":
        ax_amp.plot(
            fiducial["pivot_redshift"],
            fiducial["a_ia"],
            marker="D",
            markersize=7,
            color=color,
            linestyle="none",
            zorder=6,
            label="Fixed pivot",
        )

    # Row 3: explicitly track the moving pivot.

    if name == "pivot_redshift":
        pivot = result["parameters"][0]["pivot_redshift"]

        pivot_line = ax_amp.axvline(
            pivot,
            color=color,
            linestyle=":",
            linewidth=1.5,
            alpha=0.7,
        )

        pivot_point, = ax_amp.plot(
            pivot,
            fiducial["a_ia"],
            marker="D",
            markersize=8,
            color=color,
            linestyle="none",
            zorder=6,
            label="Moving pivot",
        )

        current["pivot_line"] = pivot_line
        current["pivot_point"] = pivot_point

    ax_amp.legend(
        loc="upper left",
        fontsize=9,
    )

    # Dynamic parameter labels on the left of each row.

    position = ax_amp.get_position()
    center = (position.y0 + position.y1) / 2

    for index, parameter in enumerate(fiducial):
        varying = parameter == name

        current[f"label_{parameter}"] = fig.text(
            position.x0 - PARAM_LABEL_GAP,
            center + (1 - index) * 0.025,
            "",
            ha="left",
            va="center",
            fontsize=13,
            color=color if varying else "0.5",
            fontweight="bold" if varying else "normal",
        )

    artists[name] = current



for ax, heading in zip(
    axes[0],
    (
        "IA amplitude",
        "Matter–intrinsic power",
        "Intrinsic–intrinsic power",
    ),
):
    ax.set_title(heading, fontsize=14, pad=14)


def update(frame):
    """Update the predictions and parameter titles."""
    updated = []

    for name, result in results.items():
        color = colors[name]
        current = artists[name]
        params = result["parameters"][frame]

        current["amplitude"].set_ydata(
            result["amplitude"][frame]
        )

        current["gi"].set_ydata(
            result["gi"][frame]
        )

        current["ii"].set_ydata(
            result["ii"][frame]
        )

        a_ia = params["a_ia"]
        eta = params["eta"]
        pivot = params["pivot_redshift"]

        if name == "pivot_redshift":
            current["pivot_line"].set_xdata([
                pivot, pivot,
            ])

            current["pivot_point"].set_xdata([
                pivot,
            ])

        values = {
            "a_ia": fr"$A_0={a_ia:+.2f}$",
            "eta": fr"$\eta={eta:+.2f}$",
            "pivot_redshift": fr"$z_{{\rm pivot}}={pivot:.2f}$",
        }

        for parameter, value in values.items():
            current[f"label_{parameter}"].set_text(value)

        updated.extend(current.values())

    return updated


animation = FuncAnimation(
    fig,
    update,
    frames=2 * n_forward - 2,
    interval=1000 / fps,
    blit=False,
    cache_frame_data=False,
)

output = (
    Path(__file__).resolve().parents[1]
    / "_static"
    / "animations"
    / "alignment_amplitude.gif"
)

output.parent.mkdir(
    parents=True,
    exist_ok=True,
)

animation.save(
    output,
    writer=PillowWriter(fps=fps),
    dpi=dpi,
)

plt.close(fig)

print(f"Saved {output}")
