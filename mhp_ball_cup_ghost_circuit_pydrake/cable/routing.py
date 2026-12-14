"""Spring visualisation helper used by elbow_low_tension Meshcat exo cables."""
from __future__ import annotations

import numpy as np


def spring_zigzag_points(
    p_start: np.ndarray,
    p_end: np.ndarray,
    n_coils: int = 6,
    amplitude: float = 0.004,
    lead_fraction: float = 0.1,
    pts_per_coil: int = 16,
) -> np.ndarray:
    """Helical coil between two endpoints with a **fixed** turn count.

    ``n_coils`` never changes with length: stretch opens pitch (turns separate),
    compression closes pitch (turns pack). Same number of turns either way.

    Returns
    -------
    pts : np.ndarray, shape (N, 3)
    """
    p0 = np.asarray(p_start, float)
    p1 = np.asarray(p_end, float)
    axis = p1 - p0
    length = np.linalg.norm(axis)
    n_coils = int(max(n_coils, 1))
    if length < 1e-9:
        return np.vstack([p0, p1])
    ax = axis / length

    tmp = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    perp1 = np.cross(ax, tmp)
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(ax, perp1)

    # Keep lead-ins short in absolute length so most of the span is coils;
    # otherwise a long spring looks like "more turns" of packed wire.
    lead_len = min(length * float(lead_fraction), 0.002)
    coil_len = length - 2 * lead_len
    if coil_len <= 1e-6:
        return np.vstack([p0, p1])

    pts = [p0, p0 + ax * lead_len]
    # More samples when stretched so the open helix stays smooth; turn count
    # is still exactly ``n_coils`` (theta advances 2π n_coils over coil_len).
    ppc = int(max(pts_per_coil, 12))
    n_total = n_coils * ppc
    for i in range(n_total + 1):
        frac = i / n_total
        t = lead_len + coil_len * frac
        theta = 2.0 * np.pi * n_coils * frac
        pts.append(
            p0
            + ax * t
            + amplitude * np.cos(theta) * perp1
            + amplitude * np.sin(theta) * perp2
        )
    pts.append(p0 + ax * (length - lead_len))
    pts.append(p1)
    return np.array(pts)
