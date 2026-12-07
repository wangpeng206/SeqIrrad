"""Common native-pixel detector and metrics, following experiment 3 MATLAB.

Arrays are [y,x]. Irradiance is relative to unit input power / target_area.
No cross-pixel smoothing, captured-power normalization, or zero-pixel exclusion.
"""
from dataclasses import dataclass
import numpy as np


class FoldError(ValueError):
    def __init__(self, count, minimum, indices):
        self.diagnostic = dict(folded_triangle_count=int(count),
                               minimum_signed_double_area=float(minimum),
                               first_triangle_indices=np.asarray(indices[:100]).tolist())
        super().__init__(f"{count} folded/degenerate mapped triangles; minimum signed double area {minimum:.12g}. No absolute-area repair is permitted.")


class DetectorExtentError(ValueError):
    def __init__(self, uv, extent):
        self.diagnostic = dict(detector_covers_all_vertices=False,
            detector_extent=list(extent),mapped_x_range=[float(uv[:,0].min()),float(uv[:,0].max())],
            mapped_y_range=[float(uv[:,1].min()),float(uv[:,1].max())])
        super().__init__("Detector does not cover the complete mapped mesh. Enlarge --extent; outside-target power would otherwise omit rays beyond the detector.")


@dataclass
class Detector:
    extent: tuple
    pixels: int
    subsamples: int = 5
    row_block: int = 32

    def __post_init__(self):
        if self.pixels < 2 or not 1 <= self.subsamples <= 64 or self.row_block < 1:
            raise ValueError("Invalid detector pixels/subsamples/row block")
        xmin, xmax, ymin, ymax = self.extent
        if not np.isfinite(self.extent).all() or xmax <= xmin or ymax <= ymin:
            raise ValueError("Invalid detector extent")
        self.xedges = np.linspace(xmin, xmax, self.pixels+1)
        self.yedges = np.linspace(ymin, ymax, self.pixels+1)
        self.x = (self.xedges[:-1]+self.xedges[1:])/2
        self.y = (self.yedges[:-1]+self.yedges[1:])/2
        self.dx, self.dy = self.xedges[1]-self.xedges[0], self.yedges[1]-self.yedges[0]
        self.pixel_area = self.dx*self.dy


def metrics(delivered, target, mask):
    mask = np.asarray(mask, bool)
    if not np.isfinite(delivered).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite detector irradiance")
    d, t = delivered[mask], target[mask]
    if not len(d) or np.sum(t*t) <= 0:
        return dict(evaluated_pixel_count=int(len(d)), available=False)
    positive = t > 0
    q = d[positive]/t[positive]
    mean = float(np.mean(q)) if len(q) else 0.
    peak_d, peak_t = float(delivered.max()), float(target.max())
    value = dict(available=True, evaluated_pixel_count=int(len(d)),
                 ratio_pixel_count=int(len(q)),
                 nrmse=float(np.sqrt(np.sum((d-t)**2)/np.sum(t*t))),
                 relative_irradiance_error_pv=float(np.ptp(d-t)),
                 delivered_peak=peak_d, target_peak=peak_t)
    if len(q):
        value.update(q_mean=mean, q_cv=float(np.std(q)/mean) if mean else None,
                     q_rms_error=float(np.sqrt(np.mean((q-1)**2))),
                     q_min=float(q.min()), q_max=float(q.max()),
                     q_pv=float(np.ptp(q)),
                     q_robust_pv=float(np.percentile(q,95,method="hazen")-
                                       np.percentile(q,5,method="hazen")))
    value["peak_normalized_nrmse"] = (float(np.sqrt(
        np.sum((d/peak_d-t/peak_t)**2)/np.sum((t/peak_t)**2))) if peak_d > 0 else None)
    return value


def _assemble(detector, delivered, target, delivered_count, target_count,
              target_area, outside_sum=None):
    full = detector.subsamples**2
    target_mask = (target_count == full) & (target > 0)
    common_mask = target_mask & (delivered_count == full)
    active_mask = (target_count > 0) | (delivered_count > 0)
    delivered_power = float(np.sum(delivered)*detector.pixel_area/target_area)
    target_power = float(np.sum(target)*detector.pixel_area/target_area)
    energy = dict(input_power=1., detector_power=delivered_power,
                  detector_energy_closure=delivered_power-1,
                  target_raster_power=target_power, target_energy_closure=target_power-1)
    if outside_sum is not None:
        outside = float(outside_sum/full*detector.pixel_area/target_area)
        energy.update(outside_target_power=outside,
                      inside_target_power=delivered_power-outside)
    return dict(delivered=delivered, target=target,
                delivered_coverage=delivered_count, target_coverage=target_count,
                target_complete_mask=target_mask, common_complete_mask=common_mask,
                xedges=detector.xedges, yedges=detector.yedges,
                primary_metrics=metrics(delivered,target,target_mask),
                common_complete_metrics=metrics(delivered,target,common_mask),
                active_domain_metrics=metrics(delivered,target,active_mask),
                energy=energy)


def integrate_pixels(detector, target_fn, target_area, delivered_fn=None,
                     progress=None):
    """Midpoint quadrature inside each native pixel; target evaluated identically."""
    n, sub = detector.pixels, detector.subsamples
    sums = np.zeros((n,n))
    target_sums = np.zeros((n,n))
    coverage = np.zeros((n,n), dtype=np.uint16)
    target_coverage = np.zeros((n,n), dtype=np.uint16)
    offsets = (np.arange(sub)+.5)/sub-.5
    outside = 0.
    k = 0
    for oy in offsets:
        for ox in offsets:
            for first in range(0,n,detector.row_block):
                stop = min(n,first+detector.row_block)
                xx,yy = np.meshgrid(detector.x+ox*detector.dx,
                                    detector.y[first:stop]+oy*detector.dy)
                uv = np.column_stack((xx.ravel(), yy.ravel()))
                t, inside = target_fn(uv)
                t = np.asarray(t,dtype=float).reshape(-1)
                inside = np.asarray(inside,bool).reshape(-1)
                t = np.where(inside,t,0.)
                if np.any(t < 0) or not np.isfinite(t).all():
                    raise ValueError("Target callback returned invalid irradiance")
                target_sums[first:stop] += t.reshape(xx.shape)
                target_coverage[first:stop] += inside.reshape(xx.shape)
                if delivered_fn is not None:
                    d, covered = delivered_fn(uv)
                    sums[first:stop] += d.reshape(xx.shape)
                    coverage[first:stop] += covered.reshape(xx.shape)
                    outside += np.sum(d[~inside])
            k += 1
            if progress:
                progress(f"Pixel quadrature {k}/{sub*sub}")
    return _assemble(detector,sums/(sub*sub),target_sums/(sub*sub),coverage,
                     target_coverage,target_area,outside if delivered_fn is not None else None)


def conservative_pixels(uv, triangles, triangle_power, target_fn, target_area,
                        detector, progress=None):
    from matplotlib.tri import Triangulation
    uv = np.asarray(uv,dtype=float)
    tri = np.asarray(triangles,dtype=np.int32)
    power = np.asarray(triangle_power,dtype=float).reshape(-1)
    if not np.isfinite(uv).all() or len(power) != len(tri) or np.any(power <= 0):
        raise ValueError("Invalid mapped mesh or source triangle powers")
    if not np.isclose(power.sum(),1.,rtol=0,atol=1e-10):
        raise ValueError("Source triangle power must sum to one; received a partial source mesh")
    a,b,c = uv[tri[:,0]],uv[tri[:,1]],uv[tri[:,2]]
    area2 = (b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    folded = np.flatnonzero(area2 <= 0)
    if len(folded):
        raise FoldError(len(folded),area2.min(),folded)
    xmin,xmax,ymin,ymax = detector.extent
    if not np.all((uv[:,0]>=xmin)&(uv[:,0]<=xmax)&(uv[:,1]>=ymin)&(uv[:,1]<=ymax)):
        raise DetectorExtentError(uv,detector.extent)
    irradiance = 2*target_area*power/area2
    # Preserve original mesh connectivity. Delaunay retriangulation in image
    # space would silently redistribute source power and hide folded cells.
    mapped = Triangulation(uv[:,0],uv[:,1],tri)
    try:
        finder = mapped.get_trifinder()
    except RuntimeError as exc:
        raise ValueError("Mapped mesh is not a valid single-valued triangulation") from exc

    def delivered(query):
        idx = finder(query[:,0],query[:,1])
        inside = idx >= 0
        d = np.zeros(len(query))
        d[inside] = irradiance[idx[inside]]
        return d,inside

    result = integrate_pixels(detector,target_fn,target_area,delivered,progress)
    xmin,xmax,ymin,ymax = detector.extent
    result["geometry"] = dict(source_nodes=len(uv),source_triangles=len(tri),
                               folded_triangles=0,minimum_signed_double_area=float(area2.min()),
                               mapped_area=float(area2.sum()/2),
                               detector_covers_all_vertices=bool(np.all(
                                   (uv[:,0]>=xmin)&(uv[:,0]<=xmax)&
                                   (uv[:,1]>=ymin)&(uv[:,1]<=ymax))))
    result["energy"]["source_triangle_power"] = float(power.sum())
    result["energy"]["source_energy_closure"] = float(power.sum()-1)
    return result


def sobol_pixels(uv, valid, target_fn, target_area, detector, progress=None):
    """Equal-power histogram, always normalized by the launched ray count."""
    uv = np.asarray(uv)
    valid = np.asarray(valid,bool)&np.isfinite(uv).all(1)
    count = len(uv)
    if count == 0:
        raise ValueError("Empty launched ray set")
    result = integrate_pixels(detector,target_fn,target_area,progress=progress)
    hits = uv[valid]
    hist,_,_ = np.histogram2d(hits[:,1],hits[:,0],bins=(detector.yedges,detector.xedges))
    delivered = hist/count*target_area/detector.pixel_area
    _,inside = target_fn(hits)
    total = detector.subsamples**2
    # With a histogram, image support cannot be inferred from nonzero counts.
    # Every target pixel (including zero-hit pixels) remains in the primary mask.
    coverage = np.full(hist.shape,total,dtype=np.uint16)
    result = _assemble(detector,delivered,result["target"],coverage,
                       result["target_coverage"],target_area)
    result["common_complete_metrics"]["definition"] = "Same target mask; histogram does not estimate geometric delivered coverage"
    result["energy"].update(launched_rays=count,valid_rays=int(valid.sum()),
                             invalid_power=float((~valid).sum()/count),
                             inside_target_power=float(np.count_nonzero(inside)/count),
                             outside_target_power=float(np.count_nonzero(~np.asarray(inside,bool))/count),
                             missed_detector_power=float((valid.sum()-hist.sum())/count))
    result["geometry"] = dict(valid_rays=int(valid.sum()),invalid_rays=int((~valid).sum()))
    return result
