"""Equal-power source sampling, with no dependency on an experiment solver."""
import numpy as np
from scipy.stats import qmc


def shirley_chiu(square):
    a = np.asarray(square, dtype=np.float64)
    x, y = a[:, 0], a[:, 1]
    r = np.where(np.abs(x) >= np.abs(y), x, y)
    theta = np.zeros(len(a))
    ix = (np.abs(x) >= np.abs(y)) & (x != 0)
    iy = (np.abs(y) > np.abs(x)) & (y != 0)
    theta[ix] = np.pi/4*y[ix]/x[ix]
    theta[iy] = np.pi/2-np.pi/4*x[iy]/y[iy]
    return np.column_stack((r*np.cos(theta), r*np.sin(theta)))


square_to_disk = shirley_chiu


def sobol_square(n, seed=20260915):
    if int(n) != n or n < 1:
        raise ValueError("Sample count must be a positive integer")
    # Draw the enclosing power-of-two sequence, then truncate explicitly.
    return 2*qmc.Sobol(2, scramble=True, seed=int(seed)).random_base2(
        int(np.ceil(np.log2(n))))[:n]-1


def sobol_disk(n, seed=20260915):
    return shirley_chiu(sobol_square(n, seed))


def square_mesh(edge):
    """Triangulate the square along Shirley–Chiu seams; total power is one.

    Odd edge counts explicitly sample both axes and the centre, avoiding a
    central triangle crossing four source-map branches. Each source triangle
    has equal square-parameter area; its disk image is curved in the exact map.
    The detector uses the linear image triangle as a finite-volume approximation.
    """
    edge = int(edge)
    if edge < 3 or edge % 2 == 0:
        raise ValueError("Disk source mesh requires an odd edge count >= 3")
    axis = np.linspace(-1, 1, edge)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    row, col = np.meshgrid(np.arange(edge-1), np.arange(edge-1), indexing="ij")
    bl = (row*edge+col).ravel()
    br, tl, tr = bl+1, bl+edge, bl+edge+1
    diagonal = ((axis[col.ravel()]+axis[col.ravel()+1]) *
                (axis[row.ravel()]+axis[row.ravel()+1])) >= 0
    first = np.column_stack((bl, br, np.where(diagonal, tr, tl)))
    second = np.column_stack((np.where(diagonal, bl, br), tr, tl))
    triangles = np.vstack((first, second)).astype(np.int32)
    return points, triangles, np.full(len(triangles), 1/len(triangles))


def square_disk_mesh(edge):
    """Mesh a uniform disk using its physical, equal-area coordinates.

    Shirley-Chiu places the nodes, but its curved images of square triangles
    are not the straight triangles used by the conservative detector. Assign
    interior power from the latter's disk area. Keeping equal square-triangle
    powers would overestimate the central density by pi/(2*sqrt(2)).

    The inscribed polygon misses circular segments at the rim. Add each
    segment's exact source flux to its adjacent boundary triangle, preserving
    the whole circular source without a global power renormalization. Only
    boundary footprints retain this curved-to-straight approximation.
    """
    square, triangles, _ = square_mesh(edge)
    points = shirley_chiu(square)
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    ab, ac = b-a, c-a
    areas = (ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0])/2
    if np.any(areas <= 0):
        raise ValueError("Disk source contains nonpositive triangle areas")

    edges = np.stack((triangles[:, [0, 1]], triangles[:, [1, 2]],
                      triangles[:, [2, 0]]), axis=1).reshape(-1, 2)
    owners = np.repeat(np.arange(len(triangles)), 3)
    _, first, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                 return_index=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Disk source mesh is not manifold")
    boundary = first[counts == 1]
    u, v = points[edges[boundary, 0]], points[edges[boundary, 1]]
    if not (np.allclose(np.linalg.norm(u, axis=1), 1., rtol=0, atol=1e-13)
            and np.allclose(np.linalg.norm(v, axis=1), 1., rtol=0, atol=1e-13)):
        raise ValueError("Disk mesh boundary vertices must lie on the unit circle")
    angles = np.arctan2(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0], np.sum(u*v, axis=1))
    if np.any(angles <= 0) or not np.isclose(angles.sum(), 2*np.pi, rtol=0, atol=1e-12):
        raise ValueError("Disk mesh boundary must wind once counterclockwise")
    segment = (angles-np.sin(angles))/2
    small = angles < 1e-3
    t = angles[small]
    segment[small] = t**3/12*(1-t*t/20+t**4/840)
    np.add.at(areas, owners[boundary], segment)
    power = areas/np.pi
    if not np.isclose(power.sum(), 1., rtol=0, atol=2e-14):
        raise ValueError("Disk source area and boundary segments do not close to pi")
    return points, triangles, power


def cap_geometry(q, theta_max):
    q = np.asarray(q, dtype=np.float64)
    x, y = q[:, 0], q[:, 1]
    k = 1-np.cos(theta_max)
    r2 = x*x+y*y
    a2 = 2*k-k*k*r2
    if np.any(a2 <= 0):
        raise ValueError("Queries exceed the spherical cap parameterization")
    a = np.sqrt(a2)
    ax, ay = -k*k*x/a, -k*k*y/a
    e = np.column_stack((a*x, a*y, 1-k*r2))
    e1 = np.column_stack((ax*x+a, ax*y, -2*k*x))
    e2 = np.column_stack((ay*x, ay*y+a, -2*k*y))
    return e, e1, e2


def uniform_launches(total, size, radius, seed):
    sobol = qmc.Sobol(2, scramble=True, seed=seed)
    for start in range(0, total, size):
        u, v = sobol.random(min(size, total-start)).T
        theta = 2*np.pi*v
        yield start, (radius*np.sqrt(u))[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
