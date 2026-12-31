"""Generate the PLIMA intrinsic alignments logo."""

from pathlib import Path
from shutil import copyfile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from plima import style

OUTPUT_DIR = Path(__file__).resolve().parent
STATIC_DIR = OUTPUT_DIR.parent / "docs" / "_static"


def make_logo(*, wordmark: bool = True) -> None:
    """Generate the PLIMA E-mode and B-mode alignment logo.

    Args:
        wordmark: Whether to include the PLIMA wordmark.
    """
    # Radius, galaxy count, rotation, ellipticity, color.
    rings = (
        (0.40, 6, 0.0, 0.48, style.BLUE),
        (0.88, 10, 45.0, 0.38, style.TEAL),
    )

    with plt.rc_context(style.rcparams):
        fig, ax = plt.subplots(
            figsize=(4, 4.5) if wordmark else (4, 4),
        )

        for radius, count, rotation, e, color in rings:
            angles = np.linspace(
                0, 2 * np.pi, count, endpoint=False,
            )

            axis_ratio = (1 - e) / (1 + e)

            for theta in angles:
                ax.add_patch(
                    Ellipse(
                        (
                            radius * np.cos(theta),
                            radius * np.sin(theta),
                        ),
                        width=0.22 / np.sqrt(axis_ratio),
                        height=0.22 * np.sqrt(axis_ratio),
                        angle=np.degrees(theta) + rotation,
                        facecolor=color,
                        edgecolor="none",
                    )
                )

        if wordmark:
            ax.text(
                0.0,
                -1.30,
                "plima",
                ha="center",
                va="center",
                fontsize=40,
                fontfamily="sans-serif",
                color=style.BLUE,
            )

        ax.set_aspect("equal")
        ax.set_xlim(-1.12, 1.12)
        ax.set_ylim(-1.55 if wordmark else -1.12, 1.12)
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
