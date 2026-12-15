"""Read-only, orthographic point-cloud preview. No Tk, GPU or external 3D dependency.

Scene rows remain tied to the original full-density section. Use a SINGLE rigid
frame at the section centre for all XYZ, including in a curved tunnel. The
unwrapped coordinates used by the 2D editor are not the 3D point positions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, radians, sin
import math
import operator

import numpy as np

from .annotations import FACILITY_IDS, LABEL_NAMES
from .selection import CLASS_COLORS, DISPLAY_RANK, SELECTION_CODE, SELECTION_COLOR


BACKGROUND_LIMIT = 160_000
MARKED_LIMIT = 160_000
LOW_BACKGROUND_LIMIT = 55_000
LOW_MARKED_LIMIT = 65_000
BLOCK = 131_072
_DRAW_BLOCK = 32_768
_BG = (15, 29, 39)
_COLORS = np.array([_BG, *(tuple(bytes.fromhex(CLASS_COLORS[k][1:])) for k in FACILITY_IDS),
                    tuple(bytes.fromhex(SELECTION_COLOR[1:]))], dtype=np.uint8)
_MARK_CODES = (*FACILITY_IDS, SELECTION_CODE)
_ROW_BITS = 32 - SELECTION_CODE.bit_length()
_ROW_MASK = (1 << _ROW_BITS) - 1


@dataclass(frozen=True)
class Camera:
    """Angles in degrees. Pan in screen pixels, increasing to the right/down."""
    yaw: float = 28.
    elevation: float = 16.
    zoom: float = 1.
    pan_x: float = 0.
    pan_y: float = 0.


@dataclass(frozen=True, eq=False)
class Scene:
    xyz: np.ndarray              # sampled XYZ minus world_center, then rotated by basis
    rows: np.ndarray             # rows of the full-density section; both 2D and 3D refer to these
    ids: np.ndarray              # original one-based PTS IDs
    codes: np.ndarray            # 0 plain, 1..7 class, SELECTION_CODE pending candidate
    world_center: np.ndarray
    basis: np.ndarray            # row vectors tangent, left, up in source XYZ
    radius: float
    total_count: int
    marked_count: int
    candidate_count: int
    class_counts: dict

    @property
    def sample_count(self):
        return len(self.rows)


def _vector(values, n, name, kinds):
    a=np.asarray(values)
    if a.shape!=(n,) or a.dtype.kind not in kinds:
        raise ValueError(f"{name} 必须与原始点逐行对应，且具有正确的数据类型")
    return a


def _take_spread(n, cap):
    """One deterministic jittered position per equally sized row-order stratum.

    Plain periodic stride can alias the scan rings. Jitter is indexed, not a
    global RNG: changing the camera never makes background points flicker.
    """
    if n<=cap:return np.arange(n,dtype=np.intp)
    if cap==0:return np.empty(0,dtype=np.intp)
    # Keep the original deterministic jitter, even at block boundaries.
    out=np.empty(cap,dtype=np.intp)
    for start in range(0,cap,_DRAW_BLOCK):
        bins=np.arange(start,min(cap,start+_DRAW_BLOCK),dtype=np.int64)
        lo=bins*n//cap; widths=(bins+1)*n//cap-lo
        seed=(bins+91).astype(np.uint64)
        seed=(seed^(seed>>16))*np.uint64(0x7feb352d)
        seed=(seed^(seed>>15))*np.uint64(0x846ca68b)
        seed^=seed>>16
        out[start:start+len(bins)]=lo+(seed%widths.astype(np.uint64)).astype(np.int64)
    return out


def _quotas(count, budget):
    """Give pending points first choice while retaining sparse saved classes."""
    budget=operator.index(budget)
    if budget<0:raise ValueError("无效的三维预览点数预算")
    order=sorted(FACILITY_IDS,key=count.__getitem__)
    active=sum(count[c]>0 for c in order)
    # Reserve up to 1/4 of a large budget for context, never the last point.
    per_class=max(1,budget//(4*max(1,active)))
    reserve=min(max(0,budget-1),sum(min(count[c],per_class) for c in order))
    pending=min(count[SELECTION_CODE],budget-reserve)
    result={SELECTION_CODE:pending}
    budget-=pending
    for j,c in enumerate(order):
        remaining=len(order)-j
        q=min(count[c],max(int(budget>0),budget//remaining))
        result[c]=q
        budget-=q
    return result


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("三维区段已切换")


def _hist(labels):
    # All labels are validated before this loop. Small blocks fit in cache and
    # avoid casting an entire uint8 label vector to intp for np.bincount.
    return [np.count_nonzero(labels==c) for c in range(SELECTION_CODE)]


def _scan(coords, n, lab, cand, eligible, marked_only, layer, cancelled):
    """Count saved and overlaid labels and fit the unsampled visible geometry."""
    blocks=np.zeros(((n+BLOCK-1)//BLOCK,SELECTION_CODE+1),np.int64)
    saved=np.zeros(SELECTION_CODE,np.int64)
    total=pending=marked=0
    low=np.full(3,np.inf)
    high=-low
    # The common unrestricted view needs no full-length flags, even for
    # unlabelled sections containing many millions of points.
    for i,counts in enumerate(blocks):
        _check(cancelled)
        start=i*BLOCK
        sl=slice(start,min(start+BLOCK,n))
        size=sl.stop-start
        use=eligible(sl) if eligible is not None else None
        included=size if use is None else np.count_nonzero(use)
        if not included:continue
        if included==size:use=None
        total+=included
        labels=lab[sl] if lab is not None else None
        if labels is None:
            counts[0]=included
        else:
            counts[:SELECTION_CODE]=_hist(labels if use is None else labels[use])
        saved+=counts[:SELECTION_CODE]
        selection=cand[sl] if cand is not None else None
        if selection is not None:
            if use is not None:selection=selection & use
            amount=np.count_nonzero(selection)
            if amount:
                if labels is None:counts[0]-=amount
                else:counts[:SELECTION_CODE]-=_hist(labels[selection])
                counts[SELECTION_CODE]=amount
                pending+=amount
        marked+=included-int(counts[0])
        if layer is not None:
            counts.fill(0)
            if layer==0:
                if selection is None:continue
                use=selection
                counts[SELECTION_CODE]=np.count_nonzero(use)
            else:
                if labels is None:continue
                cls=labels==layer
                if use is not None:cls&=use
                use=cls
                counts[layer]=np.count_nonzero(use)
        elif marked_only:
            counts[0]=0
            if labels is not None:
                cls=labels!=0
                if use is not None:cls&=use
                if selection is not None:cls|=selection
                use=cls
            elif selection is not None:use=selection
            else:continue
        if use is not None:
            visible=np.count_nonzero(use)
            if not visible:continue
            if visible==size:use=None
        for axis,arr in enumerate(coords):
            values=arr[sl]
            if use is not None:values=values[use]
            lo,hi=float(values.min()),float(values.max())
            if not math.isfinite(lo) or not math.isfinite(hi):
                raise ValueError("三维点包含非有限坐标")
            low[axis]=min(low[axis],lo)
            high[axis]=max(high[axis],hi)
    centre=np.zeros(3);radius=.5
    if np.isfinite(low[0]):
        centre=low+(high-low)*.5
        radius=float(np.linalg.norm((high-low)*.5)) or .5
    return blocks,centre,radius,total,marked,pending,{c:int(saved[c]) for c in FACILITY_IDS}


def _sample_rows(blocks, n, lab, cand, eligible, layer, bgcap, markcap, cancelled):
    """Resolve sampled within-class ranks to original input rows, one block at a time."""
    counts=blocks.sum(axis=0).tolist()
    caps=_quotas(counts,markcap)
    caps[0]=min(bgcap,counts[0])
    rows=np.empty(sum(caps.values()),dtype=np.int32 if n<2**31 else np.int64)
    codes=np.empty(len(rows),dtype=np.uint8)
    offsets=np.cumsum(blocks,axis=0)
    plans=[]
    pos=0
    for c in (0,*_MARK_CODES):
        cap=caps[c]
        if not cap:continue
        _check(cancelled)
        chosen=_take_spread(counts[c],cap)
        codes[pos:pos+cap]=c
        dest=rows[pos:pos+cap]
        pos+=cap
        if counts[c]==n:
            dest[:]=chosen
            continue
        stops=np.searchsorted(chosen,offsets[:,c])
        plans.append((c,chosen,stops,dest))
    # Each wall mask is evaluated at most twice per block, regardless of the
    # number of displayed classes. No full-section arrays of row indices.
    if plans:
        for i,counts_for_block in enumerate(blocks):
            _check(cancelled)
            start=i*BLOCK
            sl=slice(start,min(n,start+BLOCK))
            use=None
            for c,chosen,stops,dest in plans:
                left=stops[i-1] if i else 0
                right=stops[i]
                if right==left:continue
                ranks=chosen[left:right]-int(offsets[i,c]-counts_for_block[c])
                if counts_for_block[c]==sl.stop-start:
                    dest[left:right]=start+ranks
                    continue
                if c==SELECTION_CODE:
                    keep=cand[sl]
                else:
                    keep=lab[sl]==c if lab is not None else np.ones(sl.stop-start,bool)
                    if cand is not None and layer is None:keep&=~cand[sl]
                if eligible is not None:
                    if use is None:use=eligible(sl)
                    keep=keep & use
                dest[left:right]=start+np.flatnonzero(keep)[ranks]
    return rows,codes


def prepare_scene(part, labels=None, candidate=None, eligible=None, *, marked_only=False,
                  frame=None, background_limit=BACKGROUND_LIMIT, marked_limit=MARKED_LIMIT,
                  layer=None, cancelled=None):
    """Freeze a bounded sample and exact pre-sampling statistics.

    eligible may be a bool mask or a function of a row slice for large walls.
    Layer 0 isolates pending candidates, 1..7 display the saved class even
    under a selection. All counts describe the same full physical wall.
    """
    ids=np.asarray(part["id"])
    if ids.ndim!=1 or ids.dtype.kind not in "iu" or (ids.size and ids.min()<1):
        raise ValueError("三维显示需要源文件的正整数点号")
    n=ids.size
    bgcap=operator.index(background_limit);markcap=operator.index(marked_limit)
    if min(bgcap,markcap)<0 or bgcap+markcap>=_ROW_MASK:
        raise ValueError("无效的三维预览点数预算")
    if frame is None:
        basis=np.eye(3)
    else:
        a=np.asarray(frame,dtype=np.float64)
        if a.shape!=(4,3) or not np.isfinite(a).all():
            raise ValueError("三维局部坐标架无效")
        basis=a[1:].copy()
        if not np.allclose(basis@basis.T,np.eye(3),rtol=1e-5,atol=1e-5) or np.linalg.det(basis)<=0:
            raise ValueError("三维局部坐标架必须是右手正交单位基")
    fields=("x","y","z") if (frame is not None or any(k in part for k in ("x","y","z"))) else ("s","u","h")
    if not all(k in part for k in fields):raise ValueError("缺少三维点坐标")
    coords=[_vector(part[k],n,k,"fiu") for k in fields]
    if layer is not None and layer not in (0,*FACILITY_IDS):
        raise ValueError("未知的三维图层。")
    if eligible is None:inc=None
    elif callable(eligible):
        def inc(sl):
            return _vector(eligible(sl),sl.stop-sl.start,"壁带掩码","b")
    else:
        inc=_vector(eligible,n,"壁带掩码","b").__getitem__
    lab=None if labels is None else _vector(labels,n,"正式标签","iu")
    if lab is not None and n and (lab.max()>=len(LABEL_NAMES) or lab.min()<0):raise ValueError("未知标签类别")
    cand=None if candidate is None else _vector(candidate,n,"候选掩码","b")
    blocks,centre,radius,total,marked,pending,classes=_scan(
        coords,n,lab,cand,inc,marked_only,layer,cancelled)
    rows,codes=_sample_rows(blocks,n,lab,cand,inc,layer,bgcap,markcap,cancelled)
    # Subtract the source-coordinate origin in float64 before reducing precision.
    # This preserves millimetre offsets even for large georeferenced coordinates.
    xyz=np.empty((len(rows),3),dtype=np.float32)
    for start in range(0,len(rows),_DRAW_BLOCK):
        _check(cancelled)
        sl=slice(start,start+_DRAW_BLOCK)
        idx=rows[sl]
        delta=[np.subtract(v[idx],centre[i],dtype=np.float64) for i,v in enumerate(coords)]
        for i,(a,b,c) in enumerate(basis):
            xyz[sl,i]=a*delta[0]+b*delta[1]+c*delta[2]
    return Scene(xyz,rows,ids[rows],codes,centre,basis,radius,total,marked,pending,classes)


def interaction_scene(scene, low_memory=False):
    """One smaller, stable sample per scene for camera motion, with unchanged fit."""
    bgcap,markcap=(15_000,20_000) if low_memory else (36_000,40_000)
    counts=np.bincount(scene.codes,minlength=SELECTION_CODE+1).tolist()
    if counts[0]<=bgcap and scene.sample_count-counts[0]<=markcap:return scene
    quota=_quotas(counts,markcap)
    quota[0]=min(bgcap,counts[0])
    # prepare_scene emits contiguous, ascending code groups.
    take=np.empty(sum(quota.values()),np.intp)
    start=offset=0
    for c,count in enumerate(counts):
        size=quota[c]
        if size:take[offset:offset+size]=start+_take_spread(count,size)
        start+=count
        offset+=size
    return replace(scene,xyz=scene.xyz[take],ids=scene.ids[take],codes=scene.codes[take],
                   rows=scene.rows[take])


def view_basis(yaw, elevation):
    """Return (screen right, screen up, toward eye) unit vectors in the local frame."""
    if not np.isfinite([yaw,elevation]).all():raise ValueError("三维视角无效")
    a=radians(float(yaw)%360.);e=radians(float(elevation)%360.)
    ca,sa,ce,se=cos(a),sin(a),cos(e),sin(e)
    return np.array(((ca,sa,0.),(-sa*se,ca*se,ce),(sa*ce,-ca*ce,se)))


def pixels_per_unit(scene,width,height,camera=Camera()):
    """Pixels per source-coordinate unit for lengths parallel to the image plane."""
    w,h=operator.index(width),operator.index(height)
    if w<1 or h<1:raise ValueError("三维画布尺寸无效")
    if not np.isfinite([camera.zoom,camera.pan_x,camera.pan_y]).all() or camera.zoom<=0:
        raise ValueError("三维缩放或平移无效")
    return (.46*max(1,min(w-1,h-1)))*camera.zoom/scene.radius


def project_scene(scene,width,height,camera=Camera()):
    """Return one (screen x, screen y, depth toward eye) array per displayed row."""
    w,h=operator.index(width),operator.index(height)
    scale=pixels_per_unit(scene,w,h,camera)
    basis=view_basis(camera.yaw,camera.elevation).astype(np.float32)
    x,y,z=scene.xyz.T
    right,up,depth=(x*a+y*b+z*c for a,b,c in basis)
    return (right*scale+((w-1)*.5+camera.pan_x),
            -up*scale+((h-1)*.5+camera.pan_y),depth)


def _splat(flat, w, h, x, y, depth, code, start):
    """Depth-test a bounded group without constructing full-scene index buffers."""
    sl=slice(start,start+_DRAW_BLOCK)
    sx,sy=x[sl],y[sl]
    valid=(sx>=-.5)&(sx<w-.5)&(sy>=-.5)&(sy<h-.5)
    idx=np.flatnonzero(valid)
    if not len(idx):return
    idx+=start
    # High bits store sortable IEEE depth. On an exact tie, prefer candidates,
    # then a class, then plain rows. Only the sampled row index goes in the
    # low bits, never a truncated original PTS identifier.
    d=depth[idx]
    d[d==0]=0.0
    bits=d.view(np.uint32)
    ordered=np.where(bits>>31,~bits,bits^np.uint32(0x80000000))
    packed=ordered.astype(np.uint64)<<32
    types=code[idx]
    packed|=DISPLAY_RANK[types].astype(np.uint64)<<_ROW_BITS
    packed|=idx.astype(np.uint64)+1
    px=np.floor(x[idx]+.5).astype(np.intp);py=np.floor(y[idx]+.5).astype(np.intp)
    pixels=py*w+px
    np.maximum.at(flat,pixels,packed)
    # Cross splats on marked points and on sparse views. The threshold is
    # based on the full draw set, independent of the block size.
    if len(code)>=12000:
        large=types!=0
        if not large.any():return
        if not large.all():
            pixels,px,py,packed=pixels[large],px[large],py[large],packed[large]
    for move,ok in ((-1,px>0),(1,px<w-1),(-w,py>0),(w,py<h-1)):
        np.maximum.at(flat,pixels[ok]+move,packed[ok])


def render_scene(scene,width,height,camera=Camera(),*,return_ids=False):
    """Rasterize the nearest sample at each pixel, optionally returning source IDs."""
    w,h=operator.index(width),operator.index(height)
    x,y,depth=project_scene(scene,w,h,camera)
    flat=np.zeros(w*h,dtype=np.uint64)
    code=scene.codes
    for start in range(0,len(code),_DRAW_BLOCK):
        _splat(flat,w,h,x,y,depth,code,start)
    del x,y
    header=f"P6\n{w} {h}\n255\n".encode("ascii")
    buf=bytearray(header)
    buf.extend(bytes(_BG)*(w*h))
    image=np.frombuffer(buf,offset=len(header),dtype=np.uint8).reshape(-1,3)
    if return_ids:id_buffer=np.zeros(w*h,dtype=scene.ids.dtype)
    for start in range(0,len(flat),BLOCK):
        pixels=np.flatnonzero(flat[start:start+BLOCK])
        if not len(pixels):continue
        pixels+=start
        hit=(flat[pixels].astype(np.uint32)&_ROW_MASK)-1
        types=code[hit]
        color=_COLORS[types]
        plain=types==0
        if plain.any():
            t=np.clip(depth[hit[plain]]/scene.radius,-1,1)
            for col,(base,gain) in enumerate(((123,50),(159,45),(175,39))):
                color[plain,col]=np.rint(base+gain*t).astype(np.uint8)
        image[pixels]=color
        if return_ids:id_buffer[pixels]=scene.ids[hit]
    del flat
    if not return_ids:return bytes(buf)
    return bytes(buf),id_buffer.reshape(h,w)
