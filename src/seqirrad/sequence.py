"""Sequential propagation through user-supplied, physically trimmed surfaces."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from .optics import interact, unit


@dataclass(frozen=True)
class Interface:
    """intersect(P, K) returns (forward distance, normal) for each incident ray.

    K is unit length. Return infinity for a missed aperture. For a piecewise
    surface, the callback selects the first physical hit among its patches.
    """
    intersect: Callable
    n_in: float = 1.
    n_out: float = 1.
    mode: str = "refract"


def plane(point, normal, radius=None):
    """Build an intersection callback for a plane with optional circular aperture."""
    point = np.asarray(point, dtype=float)
    normal = unit(np.asarray(normal, dtype=float))
    if point.shape != (3,) or normal.shape != (3,) or not np.isfinite([point, normal]).all():
        raise ValueError("A plane needs a finite point and nonzero normal")
    if radius is not None and (not np.isfinite(radius) or radius <= 0):
        raise ValueError("Aperture radius must be positive")

    def intersect(p, k):
        denominator = k @ normal
        distance = np.divide((point - p) @ normal, denominator,
                             out=np.full(len(p), np.inf), where=abs(denominator) > 1e-14)
        if radius is not None:
            rows = np.flatnonzero(np.isfinite(distance) & (distance > 0))
            delta = p[rows] + k[rows] * distance[rows, None] - point
            distance[rows[np.linalg.norm(delta, axis=1) > radius]] = np.inf
        return distance, normal

    return intersect


def trace_sequence(origins, directions, interfaces, *, detector_z):
    """Trace a batch in listed order to a global XY detector. Lengths are in mm.

    status is 0 for a detector hit, 1 for a missed surface, 2 for total
    internal reflection, 3 for an invalid normal, 4 for a missed detector plane.
    """
    p = np.array(origins, dtype=float, copy=True)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("origins must be finite (N, 3)")
    k = unit(np.broadcast_to(directions, p.shape))
    if not np.isfinite(k).all() or not np.isfinite(detector_z):
        raise ValueError("Expected nonzero finite directions and finite detector_z")
    status = np.zeros(len(p), dtype=np.uint8)
    for surface in interfaces:
        rows = np.flatnonzero(status == 0)
        if not len(rows):
            break
        distance, normals = surface.intersect(p[rows], k[rows])
        distance = np.asarray(distance, dtype=float)
        if distance.shape != (len(rows),):
            raise ValueError("Intersection callback must return one distance per ray")
        normals = np.broadcast_to(normals, (len(rows), 3))
        hit = np.isfinite(distance) & (distance > 0)
        status[rows[~hit]] = 1
        rows = rows[hit]
        p[rows] += k[rows] * distance[hit, None]
        _, outgoing, disc = interact(k[rows], normals[hit], surface.mode, surface.n_in, surface.n_out)
        status[rows[~np.isfinite(outgoing).all(axis=1)]] = 3
        status[rows[disc < 0]] = 2
        k[rows] = outgoing
    rows = np.flatnonzero(status == 0)
    distance, _ = plane((0, 0, detector_z), (0, 0, 1))(p[rows], k[rows])
    hit = np.isfinite(distance) & (distance > 0)
    status[rows[~hit]] = 4
    xy = np.full((len(p), 2), np.nan)
    xy[rows[hit]] = p[rows[hit], :2] + k[rows[hit], :2] * distance[hit, None]
    return dict(target_xy=xy, status=status, valid=status == 0, k_out=k)
