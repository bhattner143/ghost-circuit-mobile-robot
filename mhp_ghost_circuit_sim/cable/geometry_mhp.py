"""Pure-numpy cable routing geometry for MHP (tangents, helix, arcs, lengths)."""
from __future__ import annotations

import numpy as np


def compute_tangent(
    c1,
    r1: float,
    c2,
    r2: float,
    branch: int = +1,
    kind: str = "external",
) -> tuple:
    """One external/internal tangent between circles (c1, r1) and (c2, r2).

    Works in the XY plane; Z of each centre is preserved in the output points.
    Returns (T1, T2) — tangent contact points on circle 1 and circle 2.
    """
    c1 = np.asarray(c1, float)
    c2 = np.asarray(c2, float)
    p1, p2 = c1[:2], c2[:2]
    d = p2 - p1
    D = np.linalg.norm(d)
    if D < 1e-9:
        return c1.copy(), c2.copy()
    d_hat = d / D
    perp = np.array([-d_hat[1], d_hat[0]])
    branch = 1 if branch >= 0 else -1

    if kind == "internal":
        cos_a = (r1 + r2) / D
        sin_a = np.sqrt(max(0.0, 1.0 - cos_a ** 2))
        n = cos_a * d_hat + branch * sin_a * perp
        T1 = np.array([p1[0] + r1 * n[0], p1[1] + r1 * n[1], c1[2]])
        T2 = np.array([p2[0] - r2 * n[0], p2[1] - r2 * n[1], c2[2]])
    else:  # external
        cos_a = (r1 - r2) / D
        sin_a = np.sqrt(max(0.0, 1.0 - cos_a ** 2))
        n = cos_a * d_hat + branch * sin_a * perp
        T1 = np.array([p1[0] + r1 * n[0], p1[1] + r1 * n[1], c1[2]])
        T2 = np.array([p2[0] + r2 * n[0], p2[1] + r2 * n[1], c2[2]])
    return T1, T2


def helix_pts_3d(
    center,
    radius: float,
    z_start: float,
    z_end: float,
    T_start,
    T_end,
    branch: int = +1,
    n_turns: int = 2,
    pts_per_turn: int = 48,
) -> np.ndarray:
    """Return (N, 3) helix points around *center* from T_start to T_end."""
    cx, cy = float(center[0]), float(center[1])
    a_start = np.arctan2(float(T_start[1]) - cy, float(T_start[0]) - cx)
    a_target = np.arctan2(float(T_end[1]) - cy, float(T_end[0]) - cx)
    n_extra = max(0, int(round(n_turns)) - 1)
    if branch > 0:
        delta = (a_target - a_start) % (2.0 * np.pi)
        if delta < 1e-6:
            delta += 2.0 * np.pi
        a_end = a_start + delta + n_extra * 2.0 * np.pi
    else:
        delta = (a_start - a_target) % (2.0 * np.pi)
        if delta < 1e-6:
            delta += 2.0 * np.pi
        a_end = a_start - delta - n_extra * 2.0 * np.pi
    n_pts = max(2, int(abs(a_end - a_start) / (2.0 * np.pi) * pts_per_turn))
    angles = np.linspace(a_start, a_end, n_pts)
    zs = np.linspace(z_start, z_end, n_pts)
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)
    return np.column_stack([xs, ys, zs]).astype(np.float32)


def Rz(theta: float) -> np.ndarray:
    """3×3 rotation matrix about the Z axis."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def arc_pts_3d(
    center,
    radius: float,
    T_in,
    T_out,
    n: int = 56,
    direction: str = "auto",
) -> np.ndarray:
    """Return (N, 3) arc points in the XY plane at Z=center[2]."""
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    a_in = np.arctan2(float(T_in[1]) - cy, float(T_in[0]) - cx)
    a_out = np.arctan2(float(T_out[1]) - cy, float(T_out[0]) - cx)
    if direction == "ccw":
        if a_out < a_in:
            a_out += 2.0 * np.pi
    elif direction == "cw":
        if a_out > a_in:
            a_out -= 2.0 * np.pi
    else:
        cross_z = (
            (float(T_in[0]) - cx) * (float(T_out[1]) - cy)
            - (float(T_in[1]) - cy) * (float(T_out[0]) - cx)
        )
        if cross_z > 0:
            if a_out < a_in:
                a_out += 2.0 * np.pi
        else:
            if a_out > a_in:
                a_out -= 2.0 * np.pi
    ang = np.linspace(a_in, a_out, n)
    xs = cx + radius * np.cos(ang)
    ys = cy + radius * np.sin(ang)
    return np.column_stack([xs, ys, np.full(n, cz)]).astype(np.float32)


def polyline_length_m(pts: np.ndarray) -> float:
    """Total arc length of a 3-D polyline [m]."""
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return 0.0
    seg = np.diff(pts, axis=0)
    return float(np.sum(np.linalg.norm(seg, axis=1)))


def piecewise_path_length_m(pieces: list) -> tuple[float, list[float]]:
    """Sum geometric lengths of path pieces; also return per-piece lengths [m]."""
    piece_lengths = [polyline_length_m(np.asarray(p, dtype=float)) for p in pieces]
    return float(sum(piece_lengths)), piece_lengths
