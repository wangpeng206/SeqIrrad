"""Exact compact RBF/SRBF values and analytic derivatives at off-node queries.

KD trees select every centre in the physical support, including ghost centres.
They never interpolate stored sag/intercept arrays or use a design-grid window.
All evaluation is float64, including input MAT coefficients and centre positions.
"""
import numpy as np
from scipy.spatial import cKDTree
from .sampling import cap_geometry
from .optics import unit


def _radial(d, sigma, rc, beta, order=1):
    t = (d/rc)**8
    gap = 1-t
    phi = np.exp(-(d/sigma)**2-beta*t/gap)
    tp = 8*d**7/rc**8
    f1 = -2*d/sigma**2-beta*tp/gap**2
    dphi = phi*f1
    if order < 2:
        return phi, dphi
    tpp = 56*d**6/rc**8
    f2 = -2/sigma**2-beta*(tpp/gap**2+2*tp**2/gap**3)
    return phi, dphi, phi*(f1*f1+f2)


class _Compact:
    def __init__(self, centers, weights, sigma, rc, beta=1., chunk_size=1024):
        self.centers = np.asarray(centers, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        self.sigma = np.asarray(sigma, dtype=np.float64).reshape(-1)
        self.rc = float(rc)
        self.beta = float(beta)
        self.chunk_size = int(chunk_size)
        if (len(self.centers) != len(self.weights) or
                self.sigma.size not in (1, len(self.weights))):
            raise ValueError("Centres, coefficients and kernel widths disagree")
        if (self.rc <= 0 or np.any(self.sigma <= 0) or self.beta <= 0 or
                not np.isfinite(self.centers).all() or
                not np.isfinite(self.weights).all() or self.chunk_size < 1):
            raise ValueError("Nonfinite surface data or invalid compact kernel")
        self.tree = cKDTree(self.centers)

    def _neighbors(self, query, radius):
        neighbors = self.tree.query_ball_point(query, radius, return_sorted=True)
        counts = np.fromiter((len(v) for v in neighbors), dtype=np.int64)
        if np.any(counts == 0):
            raise ValueError("Query has no RBF support; verify aperture/ghost data")
        row = np.repeat(np.arange(len(query)), counts)
        col = np.concatenate(neighbors).astype(np.int64, copy=False)
        sigma = self.sigma[0] if self.sigma.size == 1 else self.sigma[col]
        return row, col, sigma


class PlanarRBF(_Compact):
    def evaluate(self, xy, derivative_order=1):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if derivative_order not in (1, 2) or not np.isfinite(xy).all():
            raise ValueError("Finite planar queries and derivative order 1/2 required")
        names = ["z", "zx", "zy"]
        if derivative_order == 2:
            names += ["zxx", "zxy", "zyy"]
        result = {key: np.empty(len(xy)) for key in names}
        for start in range(0, len(xy), self.chunk_size):
            end = min(start+self.chunk_size, len(xy))
            q = xy[start:end]
            row, col, sigma = self._neighbors(q, self.rc)
            delta = q[row]-self.centers[col]
            d = np.linalg.norm(delta, axis=1)
            active = d < self.rc*(1-32*np.finfo(float).eps)
            row, col, delta, d = row[active], col[active], delta[active], d[active]
            if np.ndim(sigma):
                sigma = sigma[active]
            radial = _radial(d, sigma, self.rc, self.beta, derivative_order)
            phi, dphi = radial[:2]
            w = self.weights[col]
            inv = np.divide(1., d, out=np.zeros_like(d), where=d>0)
            ux, uy = delta[:, 0]*inv, delta[:, 1]*inv
            vals = [phi, dphi*ux, dphi*uy]
            if derivative_order == 2:
                ddphi = radial[2]
                radial_d = dphi*inv
                xx = (ddphi-radial_d)*ux*ux+radial_d
                yy = (ddphi-radial_d)*uy*uy+radial_d
                xy_ = (ddphi-radial_d)*ux*uy
                center = d == 0
                at_center = -2/np.asarray(sigma)**2
                xx[center] = at_center if at_center.ndim == 0 else at_center[center]
                yy[center] = at_center if at_center.ndim == 0 else at_center[center]
                vals += [xx, xy_, yy]
            for key, value in zip(names, vals):
                result[key][start:end] = np.bincount(row, weights=w*value, minlength=len(q))
        return result


class SphericalRBF(_Compact):
    def __init__(self, centers, weights, sigma, rc, beta, rho_ref, theta_max,
                 chunk_size=1024, center_tolerance=1e-7):
        super().__init__(centers, weights, sigma, rc, beta, chunk_size)
        self.rho_ref = float(rho_ref)
        self.theta_max = float(theta_max)
        self.center_tolerance = float(center_tolerance)
        if self.centers.shape[1] != 3 or not np.allclose(
                np.linalg.norm(self.centers, axis=1), 1., atol=2e-12, rtol=0):
            raise ValueError("SRBF centres must be unit directions")

    def evaluate(self, q):
        q = np.asarray(q, dtype=np.float64).reshape(-1, 2)
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite source queries")
        e, e1, e2 = cap_geometry(q, self.theta_max)
        rho = np.full(len(q), self.rho_ref)
        r1, r2 = np.zeros(len(q)), np.zeros(len(q))
        chord = 2*np.sin(self.rc/2)*(1+1e-12)
        for start in range(0, len(q), self.chunk_size):
            end = min(start+self.chunk_size, len(q))
            row, col, sigma = self._neighbors(e[start:end], chord)
            eq = e[start:end][row]
            centers = self.centers[col]
            dot = np.clip(np.einsum("ij,ij->i", eq, centers), -1., 1.)
            angle = np.arccos(dot)
            active = angle < self.rc*(1-32*np.finfo(float).eps)
            row, col, angle, dot = row[active], col[active], angle[active], dot[active]
            centers = centers[active]
            if np.ndim(sigma):
                sigma = sigma[active]
            phi, dphi = _radial(angle, sigma, self.rc, self.beta)
            den = np.sqrt(np.maximum(1-dot*dot, 1e-30))
            factor = -dphi/den
            # Match the analytic self-centre convention in the MATLAB solvers.
            factor[angle < self.center_tolerance] = 0
            da = factor*np.einsum("ij,ij->i", e1[start:end][row], centers)
            db = factor*np.einsum("ij,ij->i", e2[start:end][row], centers)
            w = self.weights[col]
            rho[start:end] += np.bincount(row, weights=w*phi, minlength=end-start)
            r1[start:end] = np.bincount(row, weights=w*da, minlength=end-start)
            r2[start:end] = np.bincount(row, weights=w*db, minlength=end-start)
        points = rho[:, None]*e
        t1 = r1[:, None]*e+rho[:, None]*e1
        t2 = r2[:, None]*e+rho[:, None]*e2
        return dict(points=points, normal=unit(np.cross(t1, t2)), incident=e,
                    rho=rho, rho1=r1, rho2=r2)
