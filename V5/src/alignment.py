"""Orthogonal tunnel coordinates fitted from a bounded, spatially spread XYZ sample.

The survey XY/Z data never change. The public coordinates are relative distance s,
horizontal cross-track u (positive left), and height h in the section plane.
"""
import numpy as np


def _fallback(hint, reason):
    hint = hint or {}
    d = np.asarray(hint.get("direction", [1., 0.]), dtype=float)[:2]
    if d.shape != (2,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-12:
        d = np.array([1., 0.])
    o = np.asarray(hint.get("origin", [0., 0.]), dtype=float)[:2]
    if o.shape != (2,) or not np.isfinite(o).all():
        o = np.zeros(2)
    return {"schema": 1, "kind": "line", "status": "fallback",
            "method": "未可靠拟合隧道断面，采用参考水平轴",
            "origin": o.tolist(), "direction": (d / np.linalg.norm(d)).tolist(),
            "line": [0., 0., 0., 0.], "quality": {"reason": reason, "support_s": []}}


def _weighted_line(x, y, x0, w):
    # Three IRLS steps, two response columns. Coordinates are centred for conditioning.
    t = x - x0
    A = np.column_stack((np.ones(len(t)), t))
    W = w.copy()
    for _ in range(3):
        sw = np.sqrt(W)
        coef = np.linalg.lstsq(sw[:, None]*A, sw[:, None]*y, rcond=None)[0]
        r = np.max(np.abs(y - A@coef), axis=1)
        scale = max(.000001, np.median(r[w > w.max()*.15])*1.65)
        W = w * np.minimum(1., scale / np.maximum(r, 1e-15))
    return coef


def _arc(model, q):
    if model["kind"] == "line":
        _, b, _, d = model["line"]
        return q * np.sqrt(1+b*b+d*d)
    knots, arc = np.asarray(model["q"]), np.asarray(model["arc"])
    q = np.asarray(q)
    return (np.interp(q, knots, arc) + np.minimum(q-knots[0], 0) * model["end_speed"][0]
            + np.maximum(q-knots[-1], 0) * model["end_speed"][1])


def _unarc(model, s):
    if model["kind"] == "line":
        _, b, _, d = model["line"]
        return np.asarray(s)/np.sqrt(1+b*b+d*d)
    knots, arc = np.asarray(model["q"]), np.asarray(model["arc"])
    return (np.interp(s, arc, knots) + np.minimum(s-arc[0], 0)/model["end_speed"][0]
            + np.maximum(s-arc[-1], 0)/model["end_speed"][1])


def _curve(m, q):
    """Centre lateral/height, first and second derivatives wrt base longitudinal q."""
    if m["kind"] == "line":
        a,b,c,d = m["line"]
        return a+b*q, c+d*q, b, d, 0., 0.
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(m["q"])
    idx = np.clip(np.searchsorted(k, q, side="right")-1, 0, len(k)-2)
    x = np.clip(q, k[0], k[-1])-k[idx]
    outside = q-np.clip(q,k[0],k[-1])
    values = []
    for cf in m["coefs"]:
        a,b,c,d = np.asarray(cf).T[:,idx]
        first = b+x*(2*c+3*d*x)
        values.append((a+x*(b+x*(c+d*x))+outside*first,
                       first, np.where(outside==0,2*c+6*d*x,0.)))
    return tuple(val for i in range(3) for val in (values[0][i],values[1][i]))


def fit_alignment(x, y, z, axis_hint=None):
    """Fit from XYZ points, not station positions. axis_hint sets sign and zero only.

    Insufficient wall/crown evidence returns a flagged reference alignment. Distances
    are in native units; orthogonal axes retain source gravity as roll reference.
    """
    fb = _fallback(axis_hint, "有效断面不足")
    x, y, z = [np.asarray(v, dtype=np.float64).ravel() for v in (x,y,z)]
    if x.shape != y.shape or x.shape != z.shape:
        raise ValueError("XYZ 样本长度不一致")
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if valid.sum() < 360:
        return fb
    a = np.column_stack((x[valid], y[valid], z[valid]))
    # Estimate initial direction after trimming isolated XY extremes (only for PCA).
    box = np.quantile(a[:,:2], [.005,.995], axis=0)
    inside = np.all((a[:,:2]>=box[0]) & (a[:,:2]<=box[1]), axis=1)
    if inside.sum() < 50:
        return fb
    eig, vectors = np.linalg.eigh(np.cov(a[inside,:2].T))
    if eig[1] <= 0 or eig[1] < 3.0 * max(eig[0], 1e-15):
        fb["quality"]["reason"] = "点云平面走向不明确"
        return fb
    direction = vectors[:,-1].copy()
    has_survey = (axis_hint is not None and
                  "缺少" not in str(axis_hint.get("method","")) and
                  axis_hint.get("direction") is not None)
    if has_survey:
        if np.dot(direction, fb["direction"]) < 0:
            direction *= -1
        orig = np.asarray(fb["origin"])
    else:
        if direction[np.argmax(np.abs(direction))] < 0:
            direction *= -1
        orig = np.median(a[:,:2], axis=0)
    lat = np.array([-direction[1], direction[0]])
    dx,dy = (a[:,:2]-orig).T
    q = dx*direction[0]+dy*direction[1]
    u = dx*lat[0]+dy*lat[1]
    h = a[:,2]
    # Use geometric span to choose station spacing, not the number of scanned points.
    qlo,qhi = np.quantile(q, [.0005,.9995])
    uw = np.diff(np.quantile(u,[.02,.98]))[0]
    if qhi-qlo <= 0 or uw <= 1e-12:
        return fb
    step = max((qhi-qlo)/128, min(uw*.3,(qhi-qlo)/16))
    edges = np.linspace(qlo,qhi, max(9,int(np.ceil((qhi-qlo)/step))+1))
    order = np.argsort(q)
    qq,uu,hh = q[order],u[order],h[order]
    ix = np.searchsorted(qq,edges)
    rows = []
    for i,j in zip(ix[:-1], ix[1:]):
        if j-i < 36:
            continue
        mask = slice(i,j)
        # Quantiles of opposing surfaces avoid following the scanner/density centroid.
        bb = np.quantile(uu[mask],[.015,.985]); zz=np.quantile(hh[mask],[.015,.985])
        w, ht = np.diff(bb)[0], np.diff(zz)[0]
        if min(w,ht) <= 1e-10:
            continue
        cy,cz = bb.mean(),zz.mean()
        radial = ((uu[mask]-cy)/(w*.5))**2+((hh[mask]-cz)/(ht*.5))**2
        if np.mean(radial < .50**2) > .12:
            continue
        rows.append((np.median(qq[mask]),cy,cz,w,ht))
    if len(rows)<7:
        return fb
    A=np.asarray(rows)
    wh=np.median(A[:,3:5],axis=0)
    A=A[np.all((A[:,3:5]>.82*wh)&(A[:,3:5]<1.23*wh),axis=1)]
    if len(A)<7 or np.ptp(A[:,0]) < 2.7*max(wh) or not .24 < wh[0]/wh[1] < 4.:
        return fb
    qs, obs = A[:,0], A[:,1:3]
    scale = float(np.median(wh)); w = np.ones(len(qs))
    coef = _weighted_line(qs,obs,0.,w)
    resid = obs - (coef[0]+qs[:,None]*coef[1])
    model={"schema":1,"status":"fitted","kind":"line","method":"点云断面中心拟合 · 三维直线",
           "origin":orig.tolist(),"direction":direction.tolist(),
           "line":[float(coef[0,0]),float(coef[1,0]),float(coef[0,1]),float(coef[1,1])]}
    # Test for coherent bending rather than fitting independent station noise.
    step_k=max(1.10*scale, 3*np.median(np.diff(qs)), np.ptp(qs)/40)
    k=np.linspace(qs[0],qs[-1],max(3,int(np.ceil(np.ptp(qs)/step_k))+1))
    smooth=np.array([_weighted_line(qs,obs,t,np.exp(-.5*((qs-t)/(1.1*step_k))**2)) for t in k])
    loc,vel=smooth[:,0,:],smooth[:,1,:]
    departures=loc-coef[0]-k[:,None]*coef[1]
    if (len(k)>=4 and np.max(np.ptp(departures,axis=0)) > .035*scale
            and np.max(np.abs(vel)) < .65):
        coeffs=[]; limits=[]
        for j in range(2):
            v0=loc[:-1,j]; dv=vel[:-1,j]; dk=np.diff(k)
            sec=np.diff(loc[:,j])/dk
            c=(3*sec-2*dv-vel[1:,j])/dk
            d=(dv+vel[1:,j]-2*sec)/dk**2
            p=np.stack((v0,dv,c,d),axis=-1)
            coeffs.append(p.tolist())
            turning=np.clip(np.divide(-c,3*d,out=np.zeros_like(c),where=np.abs(d)>1e-18),0,dk)
            limits.append(float(max(np.max(np.abs(vel[:,j])),
                                   np.max(np.abs(dv+2*c*turning+3*d*turning**2))))+1e-12)
        if np.dot(limits,limits)<.8:
            model.update(kind="curve",method="点云断面中心拟合 · 局部三维曲线",q=k.tolist(),
                         coefs=coeffs,slope_limit=limits)
            # Small smooth segments, five-point Gauss integration at each knot.
            gn,gw=np.polynomial.legendre.leggauss(5); delta=np.diff(k)
            pts=(k[:-1]+k[1:])[:,None]*.5+delta[:,None]*gn*.5
            _,_,du,dz,_,_=_curve(model,pts.ravel())
            speeds=np.sqrt(1+du**2+dz**2).reshape(pts.shape)
            arcs=np.r_[0.,np.cumsum(delta*.5*np.sum(speeds*gw,axis=1))]
            model.update(arc=arcs.tolist(),end_speed=np.sqrt(1+(vel[[0,-1]]**2).sum(axis=1)).tolist())
            model["arc"]=(arcs-_arc(model,0.)).tolist()
    yc,zc,_,_,_,_=_curve(model,qs)
    model["quality"]={"sections":len(A),"support_s":_arc(model,qs[[0,-1]]).tolist(),
                      "median_section_width":float(wh[0]),"median_section_height":float(wh[1]),
                      "median_center_residual":float(np.median(np.hypot(yc-obs[:,0],zc-obs[:,1]))),
                      "roll":"以源坐标 +Z 为竖向参考；未推定轨道超高"}
    return model


def _local_xy(m,x,y):
    dx=x-m["origin"][0]; dy=y-m["origin"][1]
    vx,vy=m["direction"]
    return dx*vx+dy*vy,-dx*vy+dy*vx


def project(model, x,y,z):
    """Return exact straight-line or local normal-plane coordinates. Vectorized."""
    x,y,z = np.broadcast_arrays(*(np.asarray(v,dtype=np.float64) for v in (x,y,z)))
    q0,u = _local_xy(model,x,y)
    if model["kind"]=="line":
        a,b,c,d = model["line"]
        q=(q0+b*(u-a)+d*(z-c))/(1+b*b+d*d)
        cy,cz = a+b*q,c+d*q
    else:
        q=q0.copy()
        # Orthogonality condition (P-C)·C'=0. Newton normally converges in 2 steps.
        # Bracket unusually remote points as well, so the page envelope stays valid.
        cy0,cz0,_,_,_,_=_curve(model,q0)
        lu,lz=model["slope_limit"]
        pad=(lu*np.abs(u-cy0)+lz*np.abs(z-cz0))/(1-lu*lu-lz*lz)+1e-7
        low,high=q0-pad,q0+pad
        for _ in range(5):
            cy,cz,b,d,by,dz=_curve(model,q)
            f=(q-q0)+(cy-u)*b+(cz-z)*d
            if not np.any(np.abs(f)>1e-8):
                break
            low=np.where(f<0,q,low); high=np.where(f>0,q,high)
            slope=1+b*b+d*d+(cy-u)*by+(cz-z)*dz
            candidate=q-np.divide(f,slope,out=np.zeros_like(f),where=np.abs(slope)>1e-12)
            q=np.where((candidate>=low)&(candidate<=high)&(slope>1e-12),candidate,(low+high)*.5)
        cy,cz,b,d,_,_=_curve(model,q)
        rem=np.abs((q-q0)+(cy-u)*b+(cz-z)*d)>1e-7
        if np.any(rem):
            # Bisection is applied only to unresolved projections.
            l=np.asarray(low[rem]); r=np.asarray(high[rem]); v=u[rem]; h0=z[rem]; t=q0[rem]
            for _ in range(40):
                mid=(l+r)*.5
                yy,zz,bb,dd,_,_=_curve(model,mid)
                neg=(mid-t)+(yy-v)*bb+(zz-h0)*dd<0
                l=np.where(neg,mid,l); r=np.where(neg,r,mid)
            q=np.asarray(q).copy(); q[rem]=(l+r)*.5
            cy,cz,b,d,_,_=_curve(model,q)
    du=u-cy; dz=z-cz; dq=q0-q
    nxy=np.sqrt(1+b*b)
    horiz=(du-b*dq)/nxy
    height=((1+b*b)*dz-d*(dq+b*du))/(nxy*np.sqrt(1+b*b+d*d))
    return _arc(model,q),horiz,height


def frame_at(model,s):
    """Return (center, tangent, left, up) as four world XYZ vectors for one s."""
    q=float(_unarc(model,float(s))); cy,cz,b,d,_,_=_curve(model,q)
    vx,vy=model["direction"]; x0,y0=model["origin"]
    p=np.array([x0+q*vx-cy*vy,y0+q*vy+cy*vx,cz])
    t=np.array([vx-b*vy,vy+b*vx,d]); t/=np.linalg.norm(t)
    left=np.array([-t[1],t[0],0.]); left/=np.linalg.norm(left)
    return p,t,left,np.cross(t,left)


def s_bounds_for_bbox(model,xyz_min,xyz_max):
    """Conservative s interval for one XYZ AABB or an (N,3) array of them."""
    lo=np.asarray(xyz_min,dtype=float); hi=np.asarray(xyz_max,dtype=float)
    mid=(lo+hi)*.5; half=(hi-lo)*.5
    vx,vy=model["direction"]; q0,up=_local_xy(model,mid[...,0],mid[...,1])
    dq=half[...,0]*abs(vx)+half[...,1]*abs(vy)
    if model["kind"]=="line":
        a,b,c,d=model["line"]; n=np.sqrt(1+b*b+d*d)
        center=(q0+b*(up-a)+d*(mid[...,2]-c))/n
        radius=(half[...,0]*abs(vx-b*vy)+half[...,1]*abs(vy+b*vx)+half[...,2]*abs(d))/n
        return center-radius-1e-7,center+radius+1e-7
    lu,lz=model["slope_limit"]
    cy,cz,_,_,_,_=_curve(model,q0)
    # |q*-q0| <= Lu |u-Y(q*)| + Lz |z-Z(q*)| at any normal-plane root.
    # Lipschitz bounds on Y,Z and the page AABB bound the RHS for every point,
    # even if the page crosses many curved segments or extends beyond the fit.
    bu=np.abs(up-cy)+half[...,0]*abs(vy)+half[...,1]*abs(vx)+lu*dq
    bz=np.abs(mid[...,2]-cz)+half[...,2]+lz*dq
    pad=(lu*bu+lz*bz)/(1-lu*lu-lz*lz)+2e-7
    return _arc(model,q0-dq-pad)-1e-7,_arc(model,q0+dq+pad)+1e-7
