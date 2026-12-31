"""Construct a lightweight interactive halo illustration."""

import numpy as np
import plotly.graph_objects as go
from halo_geometry import centers, galaxies, radii

from plima import style


def halo_figure():
    """Construct the interactive halo figure.

    Returns:
        Plotly figure containing two galaxy meshes.
    """
    fig = go.Figure()

    for color, name in (
        (style.PURPLE, "Central galaxies"),
        (style.TEAL, "Satellite galaxies"),
    ):
        fig.add_trace(
            go.Mesh3d(
                x=[],
                y=[],
                z=[],
                i=[],
                j=[],
                k=[],
                color=color,
                name=name,
                showlegend=True,
                hoverinfo="skip",
                flatshading=False,
                lighting=dict(
                    ambient=0.8,
                    diffuse=0.6,
                    specular=0.05,
                    roughness=0.9,
                ),
            )
        )

    # Smooth latitude and meridian circles.
    lines = [[], [], []]

    angle = np.linspace(0, 2 * np.pi, 121)
    sin_t = np.sin(angle)
    cos_t = np.cos(angle)

    curves = []

    for latitude in np.deg2rad([-45, 0, 45]):
        curves.append(np.array([
            np.cos(latitude) * cos_t,
            np.cos(latitude) * sin_t,
            np.full_like(angle, np.sin(latitude)),
        ]))

    for longitude in np.linspace(0, np.pi, 4, endpoint=False):
        curves.append(np.array([
            np.cos(longitude) * sin_t,
            np.sin(longitude) * sin_t,
            cos_t,
        ]))

    for center, radius in zip(centers, radii):
        for curve in curves:
            boundary = radius * curve + center[:, None]

            for axis in range(3):
                lines[axis].extend(boundary[axis].tolist())
                lines[axis].append(None)

    fig.add_trace(
        go.Scatter3d(
            x=lines[0],
            y=lines[1],
            z=lines[2],
            mode="lines",
            line=dict(color=style.BLUE, width=1.3),
            opacity=0.28,
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=centers[:, 0],
            y=centers[:, 1],
            z=centers[:, 2],
            mode="lines",
            line=dict(
                color=style.PURPLE,
                width=2,
                dash="dash",
            ),
            opacity=0.4,
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=centers[:, 0],
            y=centers[:, 1],
            z=[
                center[2] + radius + 0.15
                for center, radius in zip(centers, radii)
            ],
            mode="text",
            text=["DM halo 1", "DM halo 2"],
            textfont=dict(color=style.BLUE, size=13),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        template="simple_white",
        height=260,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=12),
        scene=dict(
            xaxis=dict(visible=False, range=[-2.6, 2.6]),
            yaxis=dict(visible=False, range=[-1.3, 1.3]),
            zaxis=dict(visible=False, range=[-1.3, 1.5]),
            aspectmode="manual",
            aspectratio=dict(x=3.8, y=1.9, z=2.0),
            dragmode=False,
            domain=dict(x=[0, 1], y=[0.12, 1]),
            camera=dict(
                eye=dict(x=0.25, y=-1.25, z=0.35),
                projection=dict(type="orthographic"),
            ),
        ),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=0.12,
            yanchor="top",
            itemclick=False,
            itemdoubleclick=False,
        ),
    )

    return fig


def galaxy_data():
    """Return galaxy geometry for browser-side rendering.

    Returns:
        Serializable galaxy positions, shapes and orientations.
    """
    data = []

    for position, initial, target, axes, color, strength in galaxies:
        if initial @ target < 0:
            target = -target

        data.append(
            dict(
                position=position.tolist(),
                initial=initial.tolist(),
                target=target.tolist(),
                axes=list(axes),
                group=0 if color == style.PURPLE else 1,
                strength=strength,
            )
        )

    return data
