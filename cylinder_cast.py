"""Generalized cylinder (tube) cast against a point cloud. Pure numpy.

Casts a cylinder from an origin along a direction and returns the first
point of the cloud inside the tube, with a PCA surface-normal estimate.

This is the trimesh-free replacement for the mesh-containment raycast in
``panoramic_point_to_scan.find_ray``. A tube is a convex body, so
membership is three comparisons per point; the old trimesh approach
(point-in-mesh parity ray tests through a 128-triangle cylinder mesh) was
~60x slower and ~15x more transient memory at identical hit points
(benchmark: ``check_trimesh_raycast.py``).

Benchmarks, one cast against the rub_parkhaus cloud tiled to N points:
    N = 0.35M:  ~10 ms,   ~14 MB transient
    N = 3.5M:   ~150 ms,  ~185 MB transient
    N = 10.5M:  ~400 ms,  ~580 MB transient
i.e. O(N) per cast at ~55 bytes/point transient; fine into the tens of
millions of points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CylinderHit", "cylinder_cast", "cylinder_cast_many"]


@dataclass
class CylinderHit:
    """Result of a cylinder cast that found a point inside the tube."""
    point: np.ndarray   # (3,) first in-tube point, world coordinates
    depth: float        # distance from origin along the ray to the hit point
    normal: np.ndarray  # (3,) unit surface normal at the hit, facing the origin


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n == 0.0:
        raise ValueError("zero-length vector")
    return v / n


def _estimate_normal(slab: np.ndarray, hit: np.ndarray, origin: np.ndarray,
                     ray_dir: np.ndarray) -> np.ndarray:
    """PCA normal of a local point slab, oriented toward the origin.

    The normal is the eigenvector of the smallest eigenvalue of the patch
    covariance. Falls back to the hit->origin direction (or -ray_dir if the
    hit is exactly at the origin) when the patch has fewer than 3 points or
    is collinear, where no plane can be defined.
    """
    to_origin = origin - hit
    if np.linalg.norm(to_origin) > 0:
        fallback = to_origin / np.linalg.norm(to_origin)
    else:
        fallback = -ray_dir
    if slab.shape[0] < 3:
        return fallback
    centered = slab - slab.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
    if eigvals[1] <= 1e-12 * eigvals[2]:  # collinear patch: no plane
        return fallback
    normal = eigvecs[:, 0]
    if normal @ to_origin < 0:
        normal = -normal
    return normal


def cylinder_cast(points, origin, direction, *, length=20.0, radius=0.3,
                  normal_band=None):
    """Cast a cylinder along ``direction`` from ``origin`` against ``points``.

    The tube is the set of points p with
        0 <= (p - origin) . d <= length
        || (p - origin) - ((p - origin) . d) d || <= radius
    where d is the unit direction. Boundary points (exactly on the tube
    surface) count as inside.

    Args:
        points: (N, 3) cloud points in world coordinates.
        origin: (3,) tube start.
        direction: (3,) ray direction, need not be normalized.
        length: tube length along the ray; None for an infinite tube.
        radius: tube radius; must be > 0.
        normal_band: depth window around the hit used for the PCA normal;
            defaults to ``radius``.

    Returns:
        CylinderHit, or None if no point lies in the tube.

    Complexity: O(N) time, O(N) transient memory, fully vectorized.
    """
    points = np.asanyarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    d = _unit(np.asarray(direction, dtype=np.float64).reshape(3))
    if radius <= 0:
        raise ValueError("radius must be > 0")
    if length is not None and length <= 0:
        raise ValueError("length must be > 0 or None")
    if points.shape[0] == 0:
        return None

    rel = points - o
    depth = rel @ d
    mask = depth >= 0.0
    if length is not None:
        mask &= depth <= length
    # squared perpendicular distance to the ray line (no sqrt needed)
    perp2 = np.einsum("ij,ij->i", rel, rel) - depth * depth
    mask &= perp2 <= radius * radius
    if not mask.any():
        return None

    cand = np.where(mask)[0]
    order = cand[np.argsort(depth[cand], kind="stable")]
    hit_idx = order[0]
    hit = points[hit_idx]
    hit_depth = float(depth[hit_idx])

    band = radius if normal_band is None else float(normal_band)
    slab = points[cand[np.abs(depth[cand] - hit_depth) <= band]]
    return CylinderHit(point=hit, depth=hit_depth,
                       normal=_estimate_normal(slab, hit, o, d))


def cylinder_cast_many(points, origins, directions, **kwargs):
    """Cast one cylinder per (origin, direction) pair.

    Returns a list aligned with the inputs, with None entries for misses.
    Note: O(len(origins) * N) — use a spatial index if you cast many rays
    against one very large cloud.
    """
    origins = np.asarray(origins, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    return [cylinder_cast(points, o, d, **kwargs) for o, d in zip(origins, directions)]
