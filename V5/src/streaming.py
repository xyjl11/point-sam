"""Memory-bounded, read-only section reuse; no editor or label state is cached."""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import os
from pathlib import Path
import threading
import uuid

MIB=1024**2
MODES=("自适应","均衡","低内存")


def ram_mib():
    if os.name=="nt":
        class Info(ctypes.Structure):
            _fields_=[("size",ctypes.c_uint32),("load",ctypes.c_uint32),
                      ("total",ctypes.c_uint64),("available",ctypes.c_uint64),("rest",ctypes.c_uint64*5)]
        info=Info()
        info.size=ctypes.sizeof(info)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            return info.total//MIB, info.available//MIB
    return 0,0


def economical(mode):
    if mode!="自适应":
        return mode=="低内存"
    total,free=ram_mib()
    return total<=8192 or free<3072


def get_mode(project):
    try:
        name=(Path(project)/"display.txt").read_text("utf8").strip()
        return name if name in MODES else MODES[0]
    except (ValueError,OSError):
        return MODES[0]


def save_mode(project,name):
    root=Path(project)
    root.mkdir(parents=True,exist_ok=True)
    if name not in MODES:
        raise ValueError("无效的性能模式")
    temp=root/f".display-{uuid.uuid4().hex}.tmp"
    try:
        temp.write_text(name,"utf8")
        temp.replace(root/"display.txt")
    finally:
        temp.unlink(missing_ok=True)


def _stamp(files):
    return tuple((s.st_ino,s.st_size,s.st_mtime_ns) for s in (p.stat() for p in files))


def _owned_bytes(part):
    # Column views may share one structured array or retain a larger page.
    owners={}
    for array in part.values():
        while hasattr(getattr(array,"base",None),"nbytes"):
            array=array.base
        owners[id(array)]=array.nbytes
    return sum(owners.values())


class SectionCache:
    """One owner per open cloud. Exclusion replacement invalidates the entire LRU.

    Only full, validated half-open sections enter this cache. Concurrent lookups
    may be made by automatic annotation. Disk reads run on the section worker.
    """
    def __init__(self,low_memory):
        self.items=OrderedDict()
        self.lock=threading.RLock()
        self.used=self.hits=self.prefetched=0
        self.set_budget(low_memory)

    def set_budget(self,low_memory):
        with self.lock:
            self.limit=(24 if low_memory else 384)*MIB
            self._trim(0)

    def _trim(self,reserve):
        while self.items and (self.used+reserve>self.limit or len(self.items)>8):
            self.used-=self.items.popitem(last=False)[1][0]

    def lookup(self,lo,hi,excluded):
        key=(float(lo),float(hi))
        with self.lock:
            rec=self.items.get(key)
            if rec is None or rec[1] is not excluded:
                return None
        size,_,files,mtime,part=rec
        valid=_stamp(files)==mtime
        with self.lock:
            if self.items.get(key) is not rec:
                return None
            if not valid:
                self.used-=size
                del self.items[key]
                return None
            self.hits+=1
            self.items.move_to_end(key)
            return part

    def read(self,cloud,lo,hi,loader,cancelled,*,warm=False):
        key=(float(lo),float(hi))
        excluded=getattr(cloud,"excluded_ids",None)
        if cancelled():
            raise InterruptedError()
        result=self.lookup(lo,hi,excluded)
        if result is not None:
            return result
        files=cloud.section_files(lo,hi)
        stamp=_stamp(files)
        with self.lock:
            if self.items and next(iter(self.items.values()))[1] is not excluded:
                self.items.clear()
                self.used=0
            if not warm and self.items and hasattr(cloud,"_pages"):
                pages=cloud._pages
                inside=(pages[:,3]>=lo)&(pages[:,4]<hi)
                # Release older sections before allocating a large new slice.
                self._trim(int(pages[inside,2].sum())*56)
        part=loader(cloud,lo,hi,cancelled=cancelled)
        if cancelled() or getattr(cloud,"excluded_ids",None) is not excluded:
            raise InterruptedError("区段请求已更新")
        if _stamp(files)!=stamp:
            raise ValueError("读取期间缓存文件发生变化，请重新打开点云")
        for a in part.values():
            a.flags.writeable=False
        size=_owned_bytes(part)
        with self.lock:
            if size<=self.limit:
                prev=self.items.pop(key,None)
                if prev:
                    self.used-=prev[0]
                self.items[key]=(size,excluded,files,stamp,part)
                self.used+=size
                self._trim(0)
                self.prefetched+=int(warm)
            elif not warm:
                self._trim(size)
        return part

    def prefetch_ok(self,cloud,start,end):
        with self.lock:
            if (start,end) in self.items or end-start>.81:
                return False
        pages=cloud._pages
        take=(pages[:,3]<=end)&(pages[:,4]>=start)
        # Page counts are conservative; they include many points outside the interval.
        upper=int(pages[take,2].sum())*56
        _,free=ram_mib()
        return upper>0 and upper<=self.limit and free*MIB>max(1536*MIB,upper*4)
