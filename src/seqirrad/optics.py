"""Vector Snell/reflection and ray intersection with an oriented detector plane.

Normals are oriented toward the incident propagation direction, matching
trace_collimated_refractive_graph.m. No Fresnel absorption is introduced:
the experiments prescribe ideal, equal-power optical transport.
"""
import numpy as np


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def interact(incident, normal, mode, n_in, n_out):
    """Apply Snell or specular reflection to a batch of unit directions."""
    normal = unit(np.broadcast_to(normal, incident.shape)).copy()
    cosine = np.einsum("ij,ij->i", incident, normal)
    flip = cosine < 0
    normal[flip] *= -1
    cosine[flip] *= -1
    discriminant = np.ones(len(incident))
    if mode == "refract":
        if not (np.isfinite(n_in) and np.isfinite(n_out) and n_in > 0 and n_out > 0):
            raise ValueError("Refractive indices must be positive")
        eta = float(n_in)/float(n_out)
        discriminant = 1-eta**2*(1-cosine**2)
        outgoing = eta*incident + (np.sqrt(np.maximum(discriminant, 0))
                                  - eta*cosine)[:, None]*normal
    elif mode == "reflect":
        outgoing = incident - 2*cosine[:, None]*normal
    else:
        raise ValueError(f"Unknown optical mode: {mode}")
    outgoing = unit(outgoing)
    return normal, outgoing, discriminant


def trace_surface(points, normal, incident, *, mode="refract", n_in=1.5,
                  n_out=1.0, plane_origin=(0., 0., 80.),
                  plane_u=(1., 0., 0.), plane_v=(0., 1., 0.)):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    incident = unit(np.broadcast_to(incident, points.shape))
    normal, outgoing, discriminant = interact(incident, normal, mode, n_in, n_out)
    valid = np.isfinite(points).all(1) & np.isfinite(outgoing).all(1) & (discriminant >= 0)
    origin = np.asarray(plane_origin, dtype=float)
    u = np.asarray(plane_u, dtype=float)
    v = np.asarray(plane_v, dtype=float)
    if not (np.isclose(u@u, 1, atol=1e-12) and np.isclose(v@v, 1, atol=1e-12)
            and abs(u@v) < 1e-12):
        raise ValueError("Detector axes must be orthonormal unit vectors")
    plane_normal = np.cross(u, v)
    den = outgoing@plane_normal
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = (origin-points)@plane_normal / den
    # The orientation of detector axes is arbitrary; positive travel distance,
    # rather than positive denominator, selects the physically forward hit.
    valid &= (np.abs(den) > 1e-14) & (distance >= 0) & np.isfinite(distance)
    hit = np.full_like(points,np.nan)
    hit[valid] = points[valid] + distance[valid,None]*outgoing[valid]
    uv = np.column_stack(((hit-origin)@u, (hit-origin)@v))
    valid &= np.isfinite(hit).all(1)
    hit[~valid] = np.nan
    uv[~valid] = np.nan
    return dict(points=points, normal=normal, incident=incident,
                outgoing=outgoing, hit=hit, uv=uv, valid=valid,
                distance=distance, discriminant=discriminant,
                tir=discriminant < 0)
