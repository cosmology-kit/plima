"""Generate the PLIMA radial alignment logo."""

from pathlib import Path
from shutil import copyfile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse

from plima import style

OUTPUT_DIR = Path(__file__).resolve().parent
STATIC_DIR = OUTPUT_DIR.parent / "docs" / "_static"


def make_logo(*, wordmark: bool = True) -> None:
    """Generate a symmetric radial alignment logo.

    Args:
        wordmark: Whether to include the PLIMA wordmark.
    """
    colors = style.get_colors(5)
    angles = np.array([30.0, 90.0, 150.0])
    radius = 1.0

    with plt.rc_context(style.rcparams):
        fig, ax = plt.subplots(figsize=(4, 3) if wordmark else (4, 2.4))

        for angle, color in zip(angles, colors[1:4][::-1]):
            theta = np.deg2rad(angle)
            x = radius * np.cos(theta)
            y = radius * np.sin(theta)

            ax.add_patch(
                Ellipse(
                    (x, y),
                    width=0.8,
                    height=0.325,
                    angle=angle,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=3.0,
                )
            )

        ax.add_patch(
            Circle(
                (0.0, 0.0),
                radius=0.065,
                facecolor=colors[4],
                edgecolor="none",
            )
        )

        if wordmark:
            ax.text(
                0.0,
                -0.35,
                "plima",
                ha="center",
                va="center",
                fontsize=40,
                fontfamily="sans-serif",
                color=colors[0],
            )

        ax.set_aspect("equal")
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-0.65 if wordmark else -0.12, 1.5)
        ax.axis("off")

        fig.subplots_adjust(
            left=0,
            right=1,
            bottom=0,
            top=1,
        )

        name = "plima_logo" if wordmark else "plima_icon"

        STATIC_DIR.mkdir(parents=True, exist_ok=True)

        for extension in ("svg", "png"):
            fig.savefig(
                OUTPUT_DIR / f"{name}.{extension}",
                transparent=True,
                bbox_inches="tight",
                pad_inches=0.05,
                dpi=style.DPI,
            )

            copyfile(
                OUTPUT_DIR / f"{name}.{extension}",
                STATIC_DIR / f"{name}.{extension}",
            )

        plt.close(fig)


if __name__ == "__main__":
    make_logo()
    make_logo(wordmark=False)
