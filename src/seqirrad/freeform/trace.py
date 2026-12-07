"""Forward, two-surface ray trace of the disk source through the fitted S1 and S2.

S2 is evaluated in t=100*(X,Y)/Z. H(t)=rho(t)*d_z is its physical axial
height, so candidate line intersections solve z-H(t(z))=0. Both actual
annular domains are tested and the first positive intersection is selected.
"""

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

from .basis import basis_matrices


STATUS = {0: "valid", 1: "outside_input", 2: "invalid_S1_or_Snell", 3: "missed_S2",
          4: "S2_wrong_side_or_TIR", 5: "no_forward_target_plane", 6: "S1_step_blocked",
          7: "S1_rehit", 8: "S2_rehit"}


def _unit(x):
    return x / np.linalg.norm(x, axis=1)[:, None]


def _transmit(k, normal, eta):
    c = np.sum(k*normal, axis=1)
    disc = 1-eta**2*(1-c*c)
    valid = (disc >= 0) & (c > 0)
    v = eta*k+(np.sqrt(np.maximum(disc, 0))-eta*c)[:, None]*normal
    return v, valid


class _Patch:
    def __init__(self, model, ring, curves, spacing):
        self.model, self.ring, self.curves = model, ring, np.asarray(curves)
        self.spacing = spacing
        self.outer = self.curves[1, 0]+abs(self.curves[1, 1])
        self.inner = self.curves[0, 0]-abs(self.curves[0, 1])
        extent = int(np.ceil((self.outer+1.5)/spacing))
        self.lo = -extent*spacing
        t = spacing*np.arange(-extent, extent+1)
        x, y = np.meshgrid(t,t)
        dz = 100./np.sqrt(10000+x*x+y*y)
        direction = np.stack((x*dz/100, y*dz/100, dz), axis=2)
        height = np.full(x.shape, float(model["reference_radius_mm"]))
        mask = model["center_ring_id"] == ring
        centers, self.coef = model["center_directions"][mask], model["coefficients_mm"][mask]
        rc = float(model["support_rad_by_ring"][ring-1])
        sigma = float(model["sigma_rad_by_ring"][ring-1])
        beta = float(model["beta"])
        max_chord2 = (2*np.sin(rc/2))**2
        for c, w in zip(centers, self.coef):
            center = 100*c[:2]/c[2]
            # Bound the gnomonic projection of the geodesic support cap.
            half = 100*rc/np.cos(np.arccos(c[2])+rc)**2
            b0 = np.searchsorted(t, center-half)
            b1 = np.searchsorted(t, center+half, side="right")
            sl = (slice(b0[1], b1[1]),slice(b0[0], b1[0]))
            d = direction[sl]
            s = (d[:,:,0]-c[0])**2+(d[:,:,1]-c[1])**2+(d[:,:,2]-c[2])**2
            keep = s < max_chord2
            a = 2*np.arcsin(.5*np.sqrt(s[keep]))
            f = (a/rc)**8
            h = height[sl]
            h[keep] += w*np.exp(-(a/sigma)**2-beta*f/(1-f))
        height *= dz
        r = np.hypot(x, y)
        c6 = np.cos(6*np.arctan2(y,x))
        valid = (r >= self.curves[0,0]+self.curves[0,1]*c6-0.4) & (
            r <= self.curves[1,0]+self.curves[1,1]*c6+0.4)
        self.bounds = (float(height[valid].min()-.04), float(height[valid].max()+.04))
        # Fourth-order centered spatial derivatives. The table extends at least
        # 1.5 mm outside the optical domain, so boundary stencils are never used
        # for an accepted surface normal.
        deriv = []
        for axis in (1,0):
            dev = (np.roll(height,2,axis)-8*np.roll(height,1,axis)
                   +8*np.roll(height,-1,axis)-np.roll(height,-2,axis))/(12*spacing)
            deriv.append(dev)
        self.tables = tuple(spline_filter(v, order=3) for v in (height,*deriv))

    def domain(self, t, pad=0.):
        r = np.hypot(t[:,0], t[:,1])
        c = np.cos(6*np.arctan2(t[:,1],t[:,0]))
        return ((r >= self.curves[0,0]+self.curves[0,1]*c-pad)
                & (r <= self.curves[1,0]+self.curves[1,1]*c+pad))

    def evaluate(self,t,gradient=True,exact=False):
        if exact:
            mats = basis_matrices(self.model,t,self.ring,order=int(gradient))
            rho = float(self.model["reference_radius_mm"])+mats[0]@self.coef
            dz = 100/np.sqrt(10000.+np.sum(t*t,axis=1))
            h = rho*dz
            if gradient:
                dr = np.column_stack((mats[1]@self.coef, mats[2]@self.coef))
                return h, dz[:,None]*dr-(h*dz**2/10000)[:,None]*t
            return h
        ij = (t[:,::-1].T-self.lo)/self.spacing
        out = [map_coordinates(a,ij,order=3,mode="nearest",prefilter=False)
               for a in self.tables[:3 if gradient else 1]]
        return (out[0],np.column_stack(out[1:])) if gradient else out[0]

    def roots(self, p, k, *, exact=False, probes=12, minimum_dz=1e-7,
              independent=False, physical_domain=True):
        count=len(p)
        best = np.full(count,np.inf)
        best_normal = np.full((count,3),np.nan)
        best_error = np.full(count,np.nan)
        if not count:
            return best,best_normal,best_error
        start = np.maximum(self.bounds[0]-(1. if independent else 0.),p[:,2]+minimum_dz)
        stop = self.bounds[1]+(1. if independent else 0.)
        s = k[:,:2]/k[:,2,None]
        a = p[:,:2]-s*p[:,2,None]
        t0 = 100*(s+a/start[:,None])
        t1 = 100*(s+a/stop)
        # Distance from a chord of angular-plane positions to either rim is
        # no greater than its length times a bound on the radial contour slope.
        chord = np.linalg.norm(t1-t0,axis=1)
        pad = chord*(1+6*np.max(np.abs(self.curves[:,1]))/max(self.inner,1.))
        keep = (start<stop) if independent else (start<stop)&self.domain(t0,pad+.005)
        rows=np.flatnonzero(keep)
        if not len(rows): return best,best_normal,best_error
        a,s,start = a[keep],s[keep],start[keep]
        prev=start
        g0=prev-self.evaluate(100*(s+a/prev[:,None]),False,exact=independent)
        for j in range(1,probes+1):
            z=start+(stop-start)*(j/probes)
            g=z-self.evaluate(100*(s+a/z[:,None]),False,exact=independent)
            ix=np.flatnonzero((g*g0 <= 0)&(best[rows] > prev))
            if len(ix):
                ai,si=a[ix],s[ix]
                dst=rows[ix]
                root=(prev[ix]*g[ix]-z[ix]*g0[ix])/(g[ix]-g0[ix]+1e-300)
                for rep in range(5):
                    t=100*(si+ai/root[:,None])
                    h,dh=self.evaluate(t,exact=exact)
                    residual=root-h
                    if np.all(np.abs(residual)<2e-10): break
                    if rep == 4: break
                    deriv=1+100*(dh*ai).sum(axis=1)/root**2
                    root-=residual/np.where(np.abs(deriv)>1e-10,deriv,np.inf)
                err=np.abs(residual)
                valid=(err<1e-7)&(root>=start[ix]-1e-10)&(root<=stop+1e-10)
                if physical_domain:
                    valid &= self.domain(t)
                sel=dst[valid]
                best[sel]=root[valid]
                best_error[sel]=err[valid]
                raw=np.column_stack((-100*dh[:,0],-100*dh[:,1],root+(dh*t).sum(axis=1)))
                best_normal[sel]=_unit(raw[valid])
            prev,g0=z,g
        return best,best_normal,best_error


class ForwardTracer:
    """Call trace_batch in chunks, typically 4096 to 32768 rays per batch."""
    def __init__(self,s1_model,s2_model,curves,seam_radius,grid_step_mm=.10,*,eval_s1=None):
        if eval_s1 is None:
            from .nurbs import eval_s1
        self.eval_s1=eval_s1
        self.s1=s1_model
        self.seam=seam_radius
        self.patches=[_Patch(s2_model,i+1,curves[2*i:2*i+2],grid_step_mm) for i in range(2)]
        # Nonnegative B-splines bound both the surface height and the two
        # derivatives by the corresponding control-net hulls. This applies to
        # the stored cubic cardinal surfaces with unit rational weights.
        self.s1_zmax=max(np.max(s1_model[f"control_z_{r}"]) for r in (1,2))+1e-7
        gradient_bounds=[]
        for r in (1,2):
            control=s1_model[f"control_z_{r}"]
            if r==1 and "polar_radial_knots_1" in s1_model:
                # XY = s*C(u), u in angular knot units. Hence
                # grad(z)·C=z_s and grad(z)·C'=z_u/s. Derivative
                # control hulls bound z_s and z_u/s (Greville linear
                # precision and common apex z). C and C' are convex
                # combinations of neighboring vertices and edge vectors.
                knots=s1_model["polar_radial_knots_1"]
                gv=s1_model["polar_greville_radii_1"]
                circ=s1_model["polar_xy_ring_vertices_1"]
                edge=np.roll(circ,-1,0)-circ
                assert np.all(control[0]==control[0,0])
                sr=np.max(np.abs(3*np.diff(control,axis=0)/(knots[4:-1]-knots[1:-4])[:,None]))
                su=np.max(np.abs((np.roll(control,-1,1)-control)[1:]/gv[1:,None]))
                det_lo=min(np.min(c[:,0]*edge[:,1]-c[:,1]*edge[:,0])
                           for c in (np.roll(circ,j,0) for j in range(-4,5)))
                assert det_lo>0
                bound=(np.max(np.linalg.norm(edge,axis=1))*sr+
                       np.max(np.linalg.norm(circ,axis=1))*su)/det_lo
                gradient_bounds.append([bound,bound])
                continue
            spacing=2*float(s1_model[f"half_width_mm_{r}"])/(len(control)-3)
            gradient_bounds.append([np.max(np.abs(np.diff(control,axis=axis)))/spacing
                                    for axis in (1,0)])
        self.s1_gradient_bound=np.max(gradient_bounds,axis=0)

    def trace_batch(self, xy, exact=True, *, probes=12, independent=False):
        if independent and not exact:
            raise ValueError("The independent bracket scan requires exact=True.")
        xy=np.asarray(xy,float)
        n=len(xy)
        r=np.linalg.norm(xy,axis=1)
        ring=np.where(r<=self.seam,1,2)
        source_valid=r<=3+1e-12
        z,zx,zy=(np.full(n,np.nan) for _ in range(3))
        if np.any(source_valid):
            z[source_valid],zx[source_valid],zy[source_valid]=self.eval_s1(
                self.s1,xy[source_valid],ring[source_valid])
        p=np.column_stack((xy,z))
        normal=_unit(np.column_stack((-zx,-zy,np.ones(n))))
        k0=np.zeros_like(p); k0[:,2]=1
        kg,ok=_transmit(k0,normal,1/1.5)
        status=np.where(r>3+1e-12,1,np.where(ok&(kg[:,2]>0),0,2)).astype(np.uint8)
        active=np.flatnonzero(status==0)
        zhit=np.full(n,np.inf)
        qnormal=np.full_like(p,np.nan)
        residual=np.full(n,np.nan)
        which=np.zeros(n,np.int8)
        for i,patch in enumerate(self.patches,1):
            candidate,qn,err=patch.roots(p[active],kg[active],exact=exact,probes=probes,
                                         independent=independent)
            take=candidate<zhit[active]
            sel=active[take]
            zhit[sel],qnormal[sel],residual[sel],which[sel]=candidate[take],qn[take],err[take],i
        hit=np.isfinite(zhit)
        status[(status==0)&~hit]=3
        q=np.full_like(p,np.nan)
        q[hit]=p[hit]+kg[hit]*((zhit[hit]-z[hit])/kg[hit,2])[:,None]
        ko,ok=_transmit(kg,qnormal,1.5)
        status[hit & ~ok]=4
        status[(status==0)&(ko[:,2]<=0)]=5
        raw=status==0
        kstart=np.flatnonzero(raw)
        t=np.full((n,2),np.nan)
        t[raw]=q[raw,:2]+ko[raw,:2]*((100-zhit[raw])/ko[raw,2])[:,None]
        opl=np.full(n,np.nan)
        opl[raw]=z[raw]+30+1.5*np.linalg.norm(q[raw]-p[raw],axis=1)+(100-zhit[raw])/ko[raw,2]
        step,rehit=self._s1_obstacles(p,kg,xy,ring,raw,zhit)
        s2_rehit=np.zeros(n,bool)
        for patch in self.patches:
            nested=patch.roots(q[raw],ko[raw],exact=exact,probes=probes,minimum_dz=2e-6,
                               independent=independent)[0]
            s2_rehit[kstart]|=np.isfinite(nested)
        status[raw&s2_rehit]=8
        status[raw&rehit]=7
        status[raw&step]=6
        return dict(P=p,Q=q,S2_normal=qnormal,k_glass=kg,k_out=ko,target_xy=t,status=status,
                    ring_s1=ring,ring_s2=which,opl=opl,hit_residual_mm=residual,step_blocked=step,
                    s1_rehit=rehit,s2_rehit=s2_rehit,valid_surface=raw,valid=status==0)

    def _s1_obstacles(self,p,kg,xy,rings,raw,zhit):
        # Exact crossing of the vertical connecting wall at the circular seam.
        a=kg[:,:2]; a2=np.sum(a*a,axis=1); b=np.sum(xy*a,axis=1)
        c=np.sum(xy*xy,axis=1)-self.seam**2
        disc=b*b-a2*c
        step=np.zeros(len(xy),bool)
        for sign in (-1,1):
            length=(-b+sign*np.sqrt(np.maximum(disc,0)))/np.maximum(a2,1e-60)
            zz=p[:,2]+length*kg[:,2]
            i=np.flatnonzero(raw&(disc>=0)&(length>1e-8)&(zz<zhit)&(zz<self.s1_zmax))
            if len(i):
                pos=xy[i]+length[i,None]*a[i]
                sides=[self.eval_s1(self.s1,pos,np.full(len(i),k))[0] for k in (1,2)]
                step[i]|=(zz[i]>=np.minimum(*sides)-1e-8)&(zz[i]<=np.maximum(*sides)+1e-8)
        # Search for re-entry into either physical S1 patch, excluding the
        # launch point. Inside a single continuous branch a sign change means
        # a second intersection. The step itself was handled above.
        rehit=np.zeros(len(xy),bool)
        # A continuous patch cannot re-intersect when z_ray-z_sag increases
        # strictly. A crossing of the circular height step can reset this
        # difference; only rays crossing its wall need the extra checks then.
        monotone=kg[:,2] > np.abs(a)@self.s1_gradient_bound
        i=np.flatnonzero(raw & (~monotone|step))
        if not len(i): return step,rehit
        previous=np.full(len(i),False)
        previous_branch=rings[i]
        prev_valid=np.ones(len(i),bool)
        for fraction in (1e-4,.005,.025,.1,.25,.5,.75,1.):
            dz=np.minimum(self.s1_zmax-p[i,2],zhit[i]-p[i,2])*fraction
            pos=xy[i]+a[i]*(dz/kg[i,2])[:,None]
            rad=np.linalg.norm(pos,axis=1)
            branch=np.where(rad<=self.seam,1,2)
            valid=rad<=3.
            under=np.zeros(len(i),bool)
            if np.any(valid):
                hh=self.eval_s1(self.s1,pos[valid],branch[valid])[0]
                under[valid]=p[i[valid],2]+dz[valid]<hh-1e-8
            rehit[i]|=valid&prev_valid&(previous!=under)&(previous_branch==branch)
            previous,prev_valid,previous_branch=under,valid,branch
        return step,rehit
