"""Compute world-frame cable path geometry for MHP routes."""
from __future__ import annotations

from typing import Literal

import numpy as np

from cable.geometry_mhp import arc_pts_3d, compute_tangent, helix_pts_3d, piecewise_path_length_m
from cable.cable_config_mhp import CableRouteConfig
from cable.types_mhp import CableLengths, CablePathData, MHPKinematics


def compute_cable_lengths_at_kin(
    kin: MHPKinematics,
    lower_route: CableRouteConfig,
    upper_route: CableRouteConfig,
) -> CableLengths:
    """Geometric taut-path lengths [m] for both cables at a given FK pose."""
    lo = compute_cable_path(lower_route, kin, "lower")
    up = compute_cable_path(upper_route, kin, "upper")
    return CableLengths(
        lower_m=lo.length_m,
        upper_m=up.length_m,
        lower_piece_m=list(lo.piece_lengths_m),
        upper_piece_m=list(up.piece_lengths_m),
    )


def compute_cable_path(
    route: CableRouteConfig,
    kin: MHPKinematics,
    cable_loc: Literal["lower", "upper"],
) -> CablePathData:
    """Compute all world-frame cable path geometry for one route at the current FK pose."""
    path_w = [kin.to_world(c.pos_in_link, c.link) for c in route.path]
    phys_w = [kin.to_world(c.pos_in_link, c.link) for c in route.physical]
    phys_r = [c.diameter_mm * 0.5e-3 for c in route.physical]

    helix_branch = +1 if cable_loc == "upper" else -1
    branch_sign_seq = route.branch_sign_seq
    kind_seq = route.kind_seq
    elbow_roller_arc_dir = route.elbow_roller_arc_dir

    T_spool_exit, T_gp1_entry = compute_tangent(
        phys_w[1], phys_r[1], phys_w[2], phys_r[2],
        branch=branch_sign_seq[0], kind=kind_seq[0],
    )
    T_gp1_exit, T_gp2_entry = compute_tangent(
        phys_w[2], phys_r[2], phys_w[3], phys_r[3],
        branch=branch_sign_seq[1], kind=kind_seq[1],
    )
    T_gp2_exit, T_gp3_entry = compute_tangent(
        phys_w[3], phys_r[3], phys_w[4], phys_r[4],
        branch=branch_sign_seq[2], kind=kind_seq[2],
    )
    T_gp3_exit, T_roller_in = compute_tangent(
        phys_w[4], phys_r[4], phys_w[5], phys_r[5],
        branch=branch_sign_seq[3], kind=kind_seq[3],
    )
    T_roller_out, _ = compute_tangent(
        phys_w[5], phys_r[5], phys_w[6], 0.0,
        branch=branch_sign_seq[4], kind=kind_seq[4],
    )

    _spool_pitch = route.spool_pitch_mm * 1e-3
    _z_helix_end = float(phys_w[1][2]) - helix_branch * route.n_spool_turns * _spool_pitch
    T_spool_exit = np.array(
        [T_spool_exit[0], T_spool_exit[1], _z_helix_end], dtype=float
    )

    pieces = [
        np.vstack(
            [
                phys_w[0].reshape(1, 3),
                helix_pts_3d(
                    phys_w[1],
                    phys_r[1],
                    float(phys_w[0][2]),
                    float(T_spool_exit[2]),
                    phys_w[0],
                    T_spool_exit,
                    branch=helix_branch,
                    n_turns=route.n_spool_turns,
                    pts_per_turn=48,
                ),
            ]
        ).astype(np.float32),
        np.array([T_spool_exit, T_gp1_entry], dtype=np.float32),
        arc_pts_3d(phys_w[2], phys_r[2], T_gp1_entry, T_gp1_exit),
        np.array([T_gp1_exit, T_gp2_entry], dtype=np.float32),
        arc_pts_3d(phys_w[3], phys_r[3], T_gp2_entry, T_gp2_exit),
        np.array([T_gp2_exit, T_gp3_entry], dtype=np.float32),
        arc_pts_3d(phys_w[4], phys_r[4], T_gp3_entry, T_gp3_exit),
        np.array([T_gp3_exit, T_roller_in], dtype=np.float32),
        arc_pts_3d(
            phys_w[5], phys_r[5], T_roller_in, T_roller_out,
            direction=elbow_roller_arc_dir,
        ),
        np.array([T_roller_out, phys_w[6]], dtype=np.float32),
    ]

    length_m, piece_lengths_m = piecewise_path_length_m(pieces)
    return CablePathData(
        route=route,
        path_w=path_w,
        phys_w=phys_w,
        phys_r=phys_r,
        T_spool_exit=T_spool_exit,
        T_gp1_entry=T_gp1_entry,
        T_gp1_exit=T_gp1_exit,
        T_gp2_entry=T_gp2_entry,
        T_gp2_exit=T_gp2_exit,
        T_gp3_entry=T_gp3_entry,
        T_gp3_exit=T_gp3_exit,
        T_roller_in=T_roller_in,
        T_roller_out=T_roller_out,
        helix_branch=helix_branch,
        pieces=pieces,
        length_m=length_m,
        piece_lengths_m=piece_lengths_m,
    )
