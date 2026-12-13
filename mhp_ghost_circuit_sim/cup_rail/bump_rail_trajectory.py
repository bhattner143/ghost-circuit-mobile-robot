"""One-way A->B rail commands with optional slow approach through bump zone Z."""

from __future__ import annotations

import numpy as np

from cup_rail.cup_cart_pendulum import bump_zone_interval


def smoothstep01(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * (3.0 - 2.0 * s)


def one_way_y(
    t: float,
    y_start: float,
    y_end: float,
    t_move: float,
    t0: float = 0.0,
) -> float:
    """A->B once, then hold at B. Smoothstep so start/stop have zero velocity."""
    if t_move <= 1e-6:
        return float(y_end)
    tau = (float(t) - float(t0)) / float(t_move)
    if tau <= 0.0:
        return float(y_start)
    if tau >= 1.0:
        return float(y_end)
    return float(y_start + smoothstep01(tau) * (y_end - y_start))


def _slow_window(
    y_start: float,
    y_end: float,
    zone_y_a: float,
    zone_y_b: float,
    pre_margin: float,
) -> tuple[float, float] | None:
    """Interval [y_lo, y_hi] where cruise speed is reduced, clipped to the path."""
    if abs(y_end - y_start) <= 1e-6:
        return None
    lo = min(y_start, y_end)
    hi = max(y_start, y_end)
    z_lo = min(float(zone_y_a), float(zone_y_b)) - float(pre_margin)
    z_hi = max(float(zone_y_a), float(zone_y_b)) + float(pre_margin)
    slow_lo = max(lo, z_lo)
    slow_hi = min(hi, z_hi)
    if slow_hi - slow_lo <= 1e-5:
        return None
    return float(slow_lo), float(slow_hi)


def bump_one_way_y(
    t: float,
    y_start: float,
    y_end: float,
    t_move: float,
    *,
    bump_y: float,
    bump_width: float,
    y_min: float,
    y_max: float,
    zone_v_scale: float = 0.25,
    pre_margin: float = 0.03,
    t0: float = 0.0,
) -> float:
    """A->B with reduced speed in a pre-contact window around zone Z.

    Fast smoothstep on the clear rail; constant slow speed through the
    approach + bump interval; fast smoothstep again after Z.  Falls back
    to ``one_way_y`` when ``zone_v_scale >= 1`` or Z does not lie on the path.
    """
    if zone_v_scale >= 1.0 - 1e-6:
        return one_way_y(t, y_start, y_end, t_move, t0)

    zone_y_a, zone_y_b = bump_zone_interval(bump_y, bump_width, y_min, y_max)
    slow = _slow_window(y_start, y_end, zone_y_a, zone_y_b, pre_margin)
    if slow is None:
        return one_way_y(t, y_start, y_end, t_move, t0)

    slow_lo, slow_hi = slow
    sign = 1.0 if y_end >= y_start else -1.0
    y_fast1_end = slow_lo
    y_fast2_start = slow_hi

    d_fast1 = abs(y_fast1_end - y_start)
    d_slow = abs(y_fast2_start - y_fast1_end)
    d_fast2 = abs(y_end - y_fast2_start)
    v_scale = max(float(zone_v_scale), 0.05)

    t_rel = d_fast1 + d_slow / v_scale + d_fast2
    if t_rel <= 1e-6:
        return one_way_y(t, y_start, y_end, t_move, t0)

    t_move = max(float(t_move), 1e-6)
    t1 = t_move * d_fast1 / t_rel
    t2 = t_move * (d_slow / v_scale) / t_rel
    t3 = t_move * d_fast2 / t_rel
    tau = float(t) - float(t0)

    if tau <= 0.0:
        return float(y_start)
    if tau >= t_move:
        return float(y_end)

    if tau <= t1:
        s = tau / max(t1, 1e-9)
        return float(y_start + sign * smoothstep01(s) * d_fast1)
    if tau <= t1 + t2:
        s = (tau - t1) / max(t2, 1e-9)
        return float(y_fast1_end + sign * s * d_slow)
    s = (tau - t1 - t2) / max(t3, 1e-9)
    return float(y_fast2_start + sign * smoothstep01(s) * d_fast2)
