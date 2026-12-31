"""Shared geometry for intrinsic alignment illustrations."""

import numpy as np

from plima import style

N_SATELLITES = 14
SEED = 42

CENTRAL_SCATTER = 0.25
SATELLITE_SCATTER = 0.40

rng = np.random.default_rng(SEED)

centers = np.array([
    [-1.25, 0.0, 0.0],
    [1.25, 0.0, 0.0],
])

radii = [0.95, 0.80]

# Unit sphere used to construct galaxy ellipsoids.
u = np.linspace(0, 2 * np.pi, 20)
v = np.linspace(0, np.pi, 12)

sphere = np.array([
    np.outer(np.cos(u), np.sin(v)),
    np.outer(np.sin(u), np.sin(v)),
    np.outer(np.ones_like(u), np.cos(v)),
])


def unit_vector(vector):
    """Normalize a three-dimensional vector."""
    return vector / np.linalg.norm(vector)


def ellipsoid(position, direction, axes):
    """Construct an oriented three-dimensional ellipsoid."""
    major = unit_vector(direction)

    reference = np.array([0.0, 0.0, 1.0])

    if abs(major @ reference) > 0.95:
        reference = np.array([0.0, 1.0, 0.0])

    minor = unit_vector(np.cross(major, reference))
    intermediate = np.cross(major, minor)

    rotation = np.column_stack([
        major, minor, intermediate,
    ])

    coordinates = (
        rotation
        @ np.diag(axes)
        @ sphere.reshape(3, -1)
    )

    return (
        coordinates.reshape(sphere.shape)
        + position[:, None, None]
    )


def scattered_direction(direction, scatter):
    """Generate an orientation with scatter around a preferred axis."""
    direction = unit_vector(direction)

    offset = rng.normal(size=3)
    offset -= (offset @ direction) * direction

    return unit_vector(direction + scatter * offset)


# Generate fixed galaxy populations.
galaxies = []

for center, radius in zip(centers, radii):
    central_direction = scattered_direction(
        np.array([1.0, 0.0, 0.0]),
        CENTRAL_SCATTER,
    )

    galaxies.append((
        center,
        unit_vector(rng.normal(size=3)),
        central_direction,
        (0.24, 0.11, 0.11),
        style.PURPLE,
        1.0,
    ))

    for _ in range(N_SATELLITES):
        radial = unit_vector(rng.normal(size=3))
        distance = radius * rng.uniform(0.30, 0.90)

        position = center + distance * radial

        target = scattered_direction(
            radial,
            SATELLITE_SCATTER,
        )

        galaxies.append((
            position,
            unit_vector(rng.normal(size=3)),
            target,
            (0.105, 0.045, 0.045),
            style.TEAL,
            1.0,
        ))
