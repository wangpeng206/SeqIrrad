"""Evaluation of cubic unit-weight polar and Cartesian NURBS patches."""
import numpy as np


def _cardinal(u, half, n):
    """Four local cubic B-splines, derivatives, and first control for each u."""
    h = 2*half/(n-3)
    coordinate = (u+half)/h
    k = np.clip(np.floor(coordinate).astype(np.intp), 0, n-4)
    a = coordinate-k
    if np.any((a < -1e-10)|(a > 1+1e-10)):
        raise ValueError("S1 query outside the stored NURBS parameter square")
    b = 1-a
    w = np.column_stack((b**3,4.-6.*a*a+3.*a**3,1.+3.*a+3.*a*a-3.*a**3,a**3)) / 6.
    d = np.column_stack((-b*b,3.*a*a-4.*a,1.+2.*a-3.*a*a,a*a)) / (2*h)
    return k,w,d


def _local(xy, half, n):
    k,x,dx = _cardinal(xy[:,0],half,n)
    l,y,dy = _cardinal(xy[:,1],half,n)
    # Last array index is x, first array index is y.
    return (l*n+k)[:,None,None] + n*np.arange(4)[None,:,None] + np.arange(4),x,y,dx,dy


def _patch_eval(control, half, xy):
    ix,bx,by,dx,dy=_local(xy,half,len(control))
    heights=control.ravel()[ix]
    def blend(x,y):
        return np.einsum("ni,nij,nj->n",y,heights,x,optimize=False)
    return blend(bx,by),blend(dx,by),blend(bx,dy)


def _angular(u,n,vertices):
    k=np.floor(u).astype(np.intp)
    a=u-k; b=1-a
    w=np.column_stack((b**3,4-6*a*a+3*a**3,1+3*a+3*a*a-3*a**3,a**3))/6
    dw=np.column_stack((-b*b,3*a*a-4*a,1+2*a-3*a*a,a*a))/2
    ids=(k[:,None]+np.arange(-1,3))%n
    return ids,w,dw,np.einsum("ij,ijk->ik",w,vertices[ids]),np.einsum("ij,ijk->ik",dw,vertices[ids])


def _radial(r,knots):
    nr=len(knots)-4
    span=np.clip(np.searchsorted(knots,r,side="right")-1,3,nr-1)
    if (r.min(initial=0)<0) or (r.max(initial=0)>knots[-1]+1e-10):
        raise ValueError("Outside inner S1 radial parameter domain")
    b=np.ones((len(r),1))
    for p in range(1,4):
        lower=b
        indices=span[:,None]+np.arange(1-p,1)
        denom=knots[indices+p]-knots[indices]
        t=(r[:,None]-knots[indices])/denom
        b=np.zeros((len(r),p+1))
        b[:,:p]+=(1-t)*lower
        b[:,1:]+=t*lower
    idx=span[:,None]+np.arange(-3,1)
    dd=3*lower/denom
    db=np.zeros_like(b)
    db[:,:3]-=dd
    db[:,1:]+=dd
    return idx,b,db


def _polar_local(xy,knots,na):
    """Invert the actual periodic polynomial XY control net, including its small radial deviation."""
    theta=np.arctan2(xy[:,1],xy[:,0])
    step=2*np.pi/na; u=theta/step
    radius=np.linalg.norm(xy,axis=1)
    axis=radius==0
    angle=np.arange(na)*step
    vertices=np.column_stack((np.cos(angle),np.sin(angle)))/(2/3+np.cos(step)/3)
    unit_xy=np.column_stack((np.cos(theta),np.sin(theta)))
    def cross(v,b):
        return v[:,0]*b[:,1]-v[:,1]*b[:,0]
    for _ in range(2):
        _,_,_,C,T=_angular(u,na,vertices)
        u-=cross(C,unit_xy)/cross(T,unit_xy)
    ai,w,dw,C,T=_angular(u,na,vertices)
    radial=radius/np.linalg.norm(C,axis=1)
    ri,b,db=_radial(radial,knots)
    jac=cross(C,T)
    rx,ry=T[:,1]/jac,-T[:,0]/jac
    ux=np.divide(-C[:,1],radial*jac,out=np.zeros_like(radial),where=~axis)
    uy=np.divide(C[:,0],radial*jac,out=np.zeros_like(radial),where=~axis)
    ix=ri[:,:,None]*na+ai[:,None,:]
    val=b[:,:,None]*w[:,None,:]
    dr=db[:,:,None]*w[:,None,:]
    du=b[:,:,None]*dw[:,None,:]
    dx=dr*rx[:,None,None]+du*ux[:,None,None]
    dy=dr*ry[:,None,None]+du*uy[:,None,None]
    # The apex has a unique position but directional slope limits. Its
    # measure-zero normal is assigned to +Z for axial diagnostic rays.
    dx[axis]=0.;dy[axis]=0.
    return ix,(val,dx,dy)


def _polar_eval(control,knots,xy):
    ix,ops=_polar_local(xy,knots,control.shape[1])
    c=control.ravel()[ix]
    return tuple(np.einsum("nij,nij->n",a,c) for a in ops)


def eval_s1(model, xy, ring_ids=None):
    """Return z, dz/dx, dz/dy in mm coordinates. Optional IDs select one-sided extensions."""
    xy=np.asarray(xy,dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite (N,2) source-plane coordinates")
    if ring_ids is None:
        ring_ids=1+(np.linalg.norm(xy,axis=1)>float(model["seam_radius_mm"])).astype(int)
    ids=np.broadcast_to(np.asarray(ring_ids), (len(xy),))
    if not np.all(np.isin(ids,[1,2])):
        raise ValueError("Invalid S1 patch ID")
    result=tuple(np.empty(len(xy)) for _ in range(3))
    for r in (1,2):
        selected=np.flatnonzero(ids==r)
        control=model[f"control_z_{r}"]
        half=float(model[f"half_width_mm_{r}"])
        for start in range(0,len(selected),32768):
            rows=selected[start:start+32768]
            if r==1 and "polar_radial_knots_1" in model:
                vals=_polar_eval(control,model["polar_radial_knots_1"],xy[rows])
            else:
                vals=_patch_eval(control,half,xy[rows])
            for dst,value in zip(result,vals):
                dst[rows]=value
    return result
