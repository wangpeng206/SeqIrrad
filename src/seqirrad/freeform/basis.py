"""Cartesian design-plane derivatives of Experiment 5's geodesic S2 radial basis."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


DESIGN_PLANE_Z_MM = 100.0


def _kernel_chord_jet(chord2, support, sigma, beta, order):
    """Value and derivatives in s=||d-c||², preserving the geodesic kernel argument."""
    # alpha²(s)=4 asin(sqrt(s)/2)² is analytic at s=0. Differentiating this
    # smooth function directly avoids the undefined gradient of alpha at a center.
    alpha = 2 * np.arcsin(0.5 * np.sqrt(chord2))
    active = alpha < support
    z = alpha[active]**2
    scaled = z / support**2
    gap = 1.0 - scaled**4
    exponent = -z / sigma**2 - beta * scaled**4 / gap
    finite = exponent > -710.0  # Same floating-point tail cutoff as spherical_fit.py
    selected = np.flatnonzero(active)[finite]
    phi = np.exp(exponent[finite])
    output = [np.zeros_like(chord2) for _ in range(order+1)]
    output[0][selected] = phi
    if order == 0:
        return output

    a, scaled, gap = alpha[selected], scaled[finite], gap[finite]
    t_z = 4 * scaled**3 / support**2
    log_z = -1 / sigma**2 - beta * t_z / gap**2
    phi_z = phi * log_z
    z_s = 1.0 / np.sinc(a/np.pi)
    output[1][selected] = phi_z * z_s
    if order == 1:
        return output

    t_zz = 12 * scaled**2 / support**4
    log_zz = -beta * (t_zz / gap**2 + 2*t_z**2 / gap**3)
    phi_zz = phi * (log_z**2 + log_zz)
    # z_ss=(sin(alpha)-alpha*cos(alpha))/(2*sin(alpha)^3). The series also
    # supplies the exact center limit 1/6 and avoids cancellation near a=0.
    small = a < 0.05
    z_ss = np.empty_like(a)
    s = chord2[selected[small]]
    z_ss[small] = 1/6 + s*(1/15 + s*(3/140 + s*(2/315)))
    large_a = a[~small]
    sin_a = np.sin(large_a)
    z_ss[~small] = (sin_a - large_a*np.cos(large_a)) / (2*sin_a**3)
    output[2][selected] = phi_zz*z_s**2 + phi_z*z_ss
    return output


def _cartesian_block(direction, inverse_norm, centers, order, support, sigma, beta):
    """Compute requested basis entries for matched direction/center pairs."""
    difference = centers - direction
    s = np.einsum("ij,ij->i", difference, difference)
    jet = _kernel_chord_jet(s, support, sigma, beta, order)
    if order == 0:
        return jet

    # With p=c·d, the tangential center vector is c-p*d. Form it from c-d
    # so an exactly coincident center has exactly zero first derivatives.
    x, y = direction[:, 0], direction[:, 1]
    tx = difference[:, 0] + 0.5*s*x
    ty = difference[:, 1] + 0.5*s*y
    sx, sy = -2*inverse_norm*tx, -2*inverse_norm*ty
    first = [jet[0], jet[1]*sx, jet[1]*sy]
    if order == 1:
        return first

    p = 1 - 0.5*s
    factor = 2 * inverse_norm**2
    sxx = factor * (2*tx*x + p*(1-x*x))
    sxy = factor * (tx*y + ty*x - p*x*y)
    syy = factor * (2*ty*y + p*(1-y*y))
    return first + [jet[2]*sx*sx + jet[1]*sxx,
                    jet[2]*sx*sy + jet[1]*sxy,
                    jet[2]*sy*sy + jet[1]*syy]


def basis_matrices(model, xy, ring: int, order=2):
    """Return ring-local CSR operators B, Bx, By, Bxx, Bxy, Byy through order.

    xy is N×2 in mm on the z=100 mm target plane; x and y are independent.
    Columns follow model['center_directions'][model['center_ring_id']==ring],
    with every auxiliary center and no symmetry ties. For order 0, 1 or 2 the
    return tuple has 1, 3 or 6 entries. Add the model's reference radius only
    to the product B@coefficients. Rows outside all supports naturally vanish.
    CSR indices/offsets are shared and read-only; copy a matrix before making
    a structural in-place edit such as eliminating explicitly stored zeros.
    """
    if ring not in (1, 2) or order not in (0, 1, 2):
        raise ValueError("Expected ring 1 or 2 and derivative order 0, 1 or 2")
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite N×2 Cartesian coordinates in mm")
    centers = np.asarray(model["center_directions"])[np.asarray(model["center_ring_id"]) == ring]
    rc = float(model["support_rad_by_ring"][ring-1])
    sigma = float(model["sigma_rad_by_ring"][ring-1])
    beta = float(model["beta"])
    if not (0 < rc < np.pi and sigma > 0 and beta > 0 and len(centers)
            and np.allclose(np.linalg.norm(centers, axis=1), 1, rtol=0, atol=2e-12)):
        raise ValueError("Invalid spherical center directions or compact kernel parameters")
    direction = np.column_stack((xy, np.full(len(xy), DESIGN_PLANE_Z_MM)))
    inverse_norm = 1.0 / np.linalg.norm(direction, axis=1)
    direction *= inverse_norm[:, None]
    tree = cKDTree(centers)
    radius = 2*np.sin(rc/2)
    counts = tree.query_ball_point(direction, radius, return_length=True)
    nnz = int(counts.sum())
    idx_dtype = np.int32 if max(nnz, len(xy), len(centers)) < 2**31 else np.int64
    offsets = np.empty(len(xy)+1, dtype=idx_dtype)
    offsets[0] = 0
    np.cumsum(counts, dtype=idx_dtype, out=offsets[1:])
    indices = np.empty(nnz, dtype=idx_dtype)
    values = [np.empty(nnz) for _ in range((1, 3, 6)[order])]
    for start in range(0, len(xy), 384):
        stop = min(start+384, len(xy))
        span = slice(offsets[start], offsets[stop])
        if span.start == span.stop:
            continue
        neighbors = tree.query_ball_point(direction[start:stop], radius, return_sorted=True)
        columns = np.concatenate(neighbors).astype(idx_dtype, copy=False)
        indices[span] = columns
        rows = np.repeat(np.arange(start, stop), counts[start:stop])
        terms = _cartesian_block(direction[rows], inverse_norm[rows], centers[columns],
                                 order, rc, sigma, beta)
        for storage, term in zip(values, terms):
            storage[span] = term
    # All operators have the same sorted candidate columns. At the compact
    # boundary an explicitly stored zero is shared as a structural entry.
    indices.flags.writeable = False
    offsets.flags.writeable = False
    return tuple(csr_matrix((v, indices, offsets), shape=(len(xy), len(centers)), copy=False)
                 for v in values)
