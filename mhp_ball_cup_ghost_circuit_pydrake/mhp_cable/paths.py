"""Locate the local ``sfil_arm_mhp/cable`` package (viz fork).

Prefers the sibling ``cable/`` under this package so edits here do not touch
repo-root ``cable/`` or ``manipulator_hybrid_planar_fusion_v3/mhp_cable``.
"""
from __future__ import annotations

import sys
from pathlib import Path


def package_root(start: Path | None = None) -> Path:
    """Return ``sfil_arm_mhp/`` (parent of ``mhp_cable/``)."""
    here = Path(start) if start is not None else Path(__file__).resolve()
    for p in (here, *here.parents):
        if (p / "mhp_cable").is_dir() and (p / "cable").is_dir():
            return p
    raise RuntimeError(
        f"Could not find sfil_arm_mhp/ (mhp_cable + cable) walking up from {here}"
    )


def repo_root_with_cable(start: Path | None = None) -> Path:
    """Return the directory that contains ``cable/`` used by this package.

    Same as ``package_root`` for the local fork (``sfil_arm_mhp/cable``).
    """
    return package_root(start)


def ensure_cable_importable(start: Path | None = None) -> Path:
    """Insert ``sfil_arm_mhp`` on ``sys.path`` so ``import cable...`` hits the fork."""
    root = package_root(start)
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return root
