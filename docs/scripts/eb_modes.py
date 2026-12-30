"""Illustrate intrinsic alignment E-mode and B-mode patterns."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse

from plima import style


style.apply()

plt.rcParams.update({
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.bottom": False,
    "axes.spines.left": False,
    "axes.spines.right": False,
})

DPI = 300
FPS = 15
N_FORWARD = 45
N_GALAXIES = 16
SEED = 42

rng = np.random.default_rng(SEED)

# Galaxy positions on two concentric rings.
radius = np.repeat([0.40, 0.82], [6, 10])

phi = np.concatenate((
    np.linspace(0, 2 * np.pi, 6, endpoint=False),
    np.linspace(0, 2 * np.pi, 10, endpoint=False),
))

x = radius * np.cos(phi)
y = radius * np.sin(phi)

# Identical initial ellipticities in every panel.
random_angle = rng.uniform(0, np.pi, N_GALAXIES)
random_amplitude = rng.uniform(0.05, 0.35, N_GALAXIES)

intrinsic = random_amplitude * np.exp(2j * random_angle)

# Illustrative radial dependence of alignment strength.
strength = 0.80 * np.exp(-radius**2 / 0.7**2)

radial = strength * np.exp(2j * phi)

patterns = (
    radial,
    -radial,
    1j * radial,
)

titles = (
    r"$E$-mode: radial",
    r"$E$-mode: tangential",
    r"$B$-mode: rotated",
)

colors = (
    style.PURPLE,
    style.PURPLE,
    style.BLUE,
)

fig, axes = plt.subplots(
    1, 3,
    figsize=(12, 6.5),
    facecolor="white",
)

fig.subplots_adjust(
    left=0.025,
    right=0.975,
    bottom=0.34,
    top=0.84,
    wspace=0.08,
)

fig.suptitle(
    r"Intrinsic alignment $E$- and $B$-modes",
    fontsize=18,
)

galaxies = []

for ax, title, color in zip(axes, titles, colors):
    ax.set_aspect("equal")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, color=color, pad=12)

    # Geometric reference curves for the ellipticity field.
    for r in (0.40, 0.82):
        ax.add_patch(
            plt.Circle(
                (0, 0),
                radius=r,
                facecolor="none",
                edgecolor="gray",
                linestyle="--",
                linewidth=0.8,
                alpha=0.20,
                zorder=1,
            )
        )

    patches = []

    for x_i, y_i, e_i, theta_i in zip(
        x, y, random_amplitude, random_angle
    ):
        axis_ratio = (1 - e_i) / (1 + e_i)

        # Fixed outline of the initial galaxy shape.
        reference = Ellipse(
            (x_i, y_i),
            width=0.18 / np.sqrt(axis_ratio),
            height=0.18 * np.sqrt(axis_ratio),
            angle=np.degrees(theta_i),
            facecolor="none",
            edgecolor="gray",
            linewidth=0.8,
            linestyle="--",
            alpha=0.22,
            zorder=3,
        )
        ax.add_patch(reference)

        ellipse = Ellipse(
            (x_i, y_i),
            width=0.18,
            height=0.18,
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            alpha=0.8,
            zorder=4,
        )
        ax.add_patch(ellipse)
        patches.append(ellipse)

    galaxies.append(patches)

# Local spin-2 distortion illustrations.
crosses = []

angle = np.linspace(0, 2 * np.pi, 200)
circle = 0.8 * np.array([
    np.cos(angle),
    np.sin(angle),
])

cross_labels = (
    "Radial stretching",
    "Tangential stretching",
    "45°-rotated stretching",
)

for ax, color, label in zip(axes, colors, cross_labels):
    position = ax.get_position()

    cross_ax = fig.add_axes([
        position.x0 + position.width / 2 - 0.065,
        0.09,
        0.13,
        0.20,
    ])

    cross_ax.set_aspect("equal")
    cross_ax.set_xlim(-1.3, 1.3)
    cross_ax.set_ylim(-1.3, 1.3)
    cross_ax.axis("off")

    # Undistorted reference cross.
    cross_ax.plot(
        [-0.8, 0.8], [0, 0],
        color="gray", linestyle="--", alpha=0.5,
    )
    cross_ax.plot(
        [0, 0], [-0.8, 0.8],
        color="gray", linestyle="--", alpha=0.5,
    )

    line1, = cross_ax.plot([], [], color=color, lw=3)
    line2, = cross_ax.plot([], [], color=color, lw=3)

    fig.text(
        position.x0 + position.width / 2,
        0.065,
        label,
        ha="center",
        va="top",
        fontsize=11,
    )

    cross_ax.plot(
        *circle,
        color="gray",
        linestyle="--",
        linewidth=1,
        alpha=0.35,
    )

    outline, = cross_ax.plot(
        [], [],
        color=color,
        linewidth=1.5,
        alpha=0.45,
    )

    crosses.append((line1, line2, outline))


# Smooth forward and reverse evolution.
phase = np.linspace(0, np.pi, N_FORWARD)
forward = 0.5 * (1 - np.cos(phase))

frames = np.concatenate((
    np.zeros(8),
    forward,
    np.ones(15),
    forward[-2:0:-1],
))


def update(fraction):
    """Interpolate between random and coherent ellipticity fields."""
    for patches, pattern in zip(galaxies, patterns):
        ellipticity = (
            (1 - fraction) * intrinsic
            + fraction * pattern
        )

        amplitude = np.abs(ellipticity)
        angle = 0.5 * np.angle(ellipticity)

        for ellipse, e, theta in zip(
            patches, amplitude, angle
        ):
            axis_ratio = (1 - e) / (1 + e)

            ellipse.width = 0.18 / np.sqrt(axis_ratio)
            ellipse.height = 0.18 * np.sqrt(axis_ratio)
            ellipse.angle = np.degrees(theta)

    # Apply a local symmetric, trace-free distortion.
    for (line1, line2, outline), theta in zip(
        crosses, [0, np.pi / 2, np.pi / 4]
    ):
        e = 0.5 * fraction

        distortion = np.array([
            [np.cos(2 * theta), np.sin(2 * theta)],
            [np.sin(2 * theta), -np.cos(2 * theta)],
        ])

        transform = np.eye(2) + e * distortion

        horizontal = transform @ np.array([
            [-0.8, 0.8],
            [0.0, 0.0],
        ])

        vertical = transform @ np.array([
            [0.0, 0.0],
            [-0.8, 0.8],
        ])

        line1.set_data(*horizontal)
        line2.set_data(*vertical)
        outline.set_data(*(transform @ circle))


animation = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=1000 / FPS,
    repeat=True,
)

output = (
    Path(__file__).resolve().parents[1]
    / "_static"
    / "animations"
    / "eb_modes.gif"
)

output.parent.mkdir(parents=True, exist_ok=True)

animation.save(
    output,
    writer=PillowWriter(fps=FPS),
    dpi=DPI,
)

plt.close(fig)

print(f"Saved animation to {output}")
