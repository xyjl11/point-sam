"""One cache per render worker. Never store mutable points, edits or Tk objects."""
from __future__ import annotations
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import weakref

import numpy as np

from .projection import density_image, raster_ppm
from .selection import overlay_ppm, DISPLAY_RANK, SELECTION_CODE, _LUT


class _View(ct.Structure):
    _fields_=[(k,ct.c_double) for k in ("x0","x1","y0","y1","sx","sy")]+[
        ("width",ct.c_int32),("height",ct.c_int32)]


@lru_cache(maxsize=1)
def native():
    if os.name!="nt" or ct.sizeof(ct.c_void_p)!=8 or os.environ.get("V4_NUMPY_RASTER")=="1":
        return None
    try:
        dll=ct.CDLL(str(Path(__file__).resolve().with_name("raster_fast_x64.dll")))
        ptr=ct.c_void_p
        dll.density.argtypes=[ct.POINTER(_View),ct.c_size_t]+[ptr]*5
        dll.density.restype=None
        dll.composite.argtypes=[ct.POINTER(_View),ct.c_size_t]+[ptr]*8+[ct.c_int]*2+[ptr]*2
        dll.composite.restype=ct.c_int
        return dll
    except (OSError,AttributeError):
        return None


def _ptr(a):
    return None if a is None else a.ctypes.data


def _xy(x,y):
    return all(isinstance(a,np.ndarray) and a.ndim==1 and a.dtype==np.float64 and
               a.flags.c_contiguous and a.flags.aligned for a in (x,y)) and len(x)==len(y)<2**32


def _valid(a,n,dtype):
    return a is None or (isinstance(a,np.ndarray) and a.dtype==dtype and
                         a.shape==(n,) and a.flags.c_contiguous)


class RasterCache:
    """Cache the immutable background only, plus an optional point-to-pixel map.

    The editor supplies fresh overlays on every request. Weak references avoid
    retaining previously displayed slices while the view or file changes.
    """
    def __init__(self):
        self.key=self.ids=self.background=self.pixels=None
        self.geometry=None
        self.hits=self.renders=0

    def reset(self):
        self.key=self.ids=self.background=self.pixels=self.geometry=None

    def prepare(self,x,y,key,build):
        old=self.geometry
        if old is not None and old[0]() is x and old[1]() is y and old[2]==key:
            return old[3]
        data=build()
        self.geometry=weakref.ref(x),weakref.ref(y),key,data
        return data

    def draw(self,x,y,w,h,bounds,eligible=None,*,overlay=None,axis="u",low_memory=False,temporary=False):
        w,h=int(w),int(h)
        b=tuple(map(float,bounds))
        x0,x1,y0,y1=b
        if min(w,h)<1 or w*h>=2**31 or not np.isfinite(b).all() or x0>=x1 or y0>=y1:
            raise ValueError("无效的视图尺寸或范围")
        dll=native()
        view=_View(*b,(w-1)/(x1-x0),(h-1)/(y1-y0),w,h)
        key=(w,h,b,low_memory)
        refs=self.ids
        same=(not temporary and self.key==key and refs is not None and refs[0]() is x and refs[1]() is y
              and (refs[2] is not None and refs[2]() is eligible if eligible is not None else refs[2] is None))
        if same:
            self.hits+=1
            ppm,pixels=self.background,self.pixels
        else:
            self.renders+=1
            pixels=None
            if dll and _xy(x,y) and _valid(eligible,len(x),np.bool_):
                counts=np.zeros(w*h,np.uint32)
                if not temporary and not low_memory and len(x)<=8_000_000:
                    pixels=np.empty(len(x),np.int32)
                dll.density(ct.byref(view),len(x),_ptr(x),_ptr(y),_ptr(eligible),_ptr(counts),_ptr(pixels))
                ppm=density_image(counts,w,h)
            else:
                ppm=raster_ppm(x,y,w,h,b,eligible=eligible)
            if not temporary:
                self.ids=weakref.ref(x),weakref.ref(y),weakref.ref(eligible) if eligible is not None else None
                self.key,self.pixels,self.background=key,pixels,ppm
        if overlay is None:
            return ppm
        part,labels,selected,target=overlay
        ox,oy=part[axis],part["h"]
        if ox is not x or oy is not y:
            # Side overview uses a sample as background, but overlays always
            # come from the actual full segment, never from sample row numbers.
            pixels=None
        n=len(ox)
        if (dll and _xy(ox,oy) and _valid(labels,n,np.uint8) and
                _valid(selected,n,np.bool_) and _valid(eligible,n,np.bool_)):
            start=len(ppm)-w*h*3
            rgb=np.frombuffer(ppm,np.uint8,offset=start).copy()
            layer=np.zeros(w*h,np.uint8)
            ok=dll.composite(ct.byref(view),n,_ptr(ox),_ptr(oy),_ptr(eligible),_ptr(pixels),
                    _ptr(labels),_ptr(selected),_ptr(DISPLAY_RANK),_ptr(_LUT),SELECTION_CODE,
                    int(target) if target is not None else -1,_ptr(layer),_ptr(rgb))
            if not ok:
                raise ValueError("出现无效的类别")
            return ppm[:start]+rgb.tobytes()
        if eligible is not None:
            if labels is not None:
                labels=np.where(eligible,labels,0)
            if selected is not None:
                selected=selected & eligible
        return overlay_ppm(ppm,ox,oy,w,h,b,labels,selected,target_label=target)


def sampled_view(x,y,eligible,overlay,axis,budget):
    """Bound transient drawing cost. Result is never an input to selection."""
    def rows(n):
        return slice(None,None,max(1,(n+budget-1)//budget))
    k=rows(len(x))
    xx,yy=np.ascontiguousarray(x[k]),np.ascontiguousarray(y[k])
    if eligible is not None:
        eligible=np.ascontiguousarray(eligible[k])
    if overlay is not None:
        part,labels,selected,target=overlay
        if part[axis] is x and part["h"] is y:
            p={axis:xx,"h":yy}
        else:
            k=rows(len(part["h"]))
            p={c:np.ascontiguousarray(part[c][k]) for c in (axis,"h")}
        overlay=(p,np.ascontiguousarray(labels[k]) if labels is not None else None,
                 np.ascontiguousarray(selected[k]) if selected is not None else None,target)
    return xx,yy,eligible,overlay
