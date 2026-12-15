"""Desktop browser and full-resolution point annotation. Run python -m src.viewer."""
from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import tkinter as tk
import uuid
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .point_cache import open_cloud
from .display import RasterCache, sampled_view
from .streaming import SectionCache, economical, get_mode, save_mode
from .projection import fit_bounds
from .editor_ui import Editor
from .workbench import Workbench
from .scene3d_ui import Scene3DWindow
from .side_controls import SideControls
from .workflow import Workflow
from .auto_ui import AutoPanel
from .auto_jobs import FACILITIES
from .denoise import without_ids
from .tracking_ui import TrackingWindow
from .sam_controls import SamControls
from .side_detail import equal_fit, metric_bounds, view_scale, side_fit_bounds, wall_bounds, wall_mask

ROOT = Path(__file__).resolve().parents[1]
_DEMO_PTS = Path("20260930-10号线-BLK360-1") / "2026-09-30-BLK360-1.pts"
DEFAULT_SOURCE = next((p for p in (ROOT/_DEMO_PTS, ROOT.parent/_DEMO_PTS) if p.is_file()), ROOT/_DEMO_PTS)
PAGE, INK, MUTED = "#edf2f5", "#172d40", "#486170"
CARD, BORDER, PLOT, TICK = "#ffffff", "#cbd8df", "#142330", "#b8cbd5"
ACCENT, BAND = "#08736f", "#60dfc5"
FONT = "Microsoft YaHei UI"
MAX_SPAN = 5.0
LINE10_SHA256 = "dd7be56d8d4b39f5075b89e44a8fe1dbdc70fc7004a18ce5c9232e3f1c5067b0"
SIDE_HINT = "拖选区段，双击某处看详图，或点上方左壁、右壁。"

# Physical landmark measured in the original survey basis. Only this demo uses
# the old survey coordinates. Its XYZ anchors are projected into the current
# tunnel frame each time. Cloud sections and measured heights use the new frame.
_DEMO_O = (-.000179837, .000223398)
_DEMO_D = (-.7462914841, -.6656192761)


def _last_source(project_root):
    try:
        saved=json.loads((Path(project_root)/"viewer_settings.json").read_text("utf-8"))
        value=saved.get("last_source")
        if isinstance(value,str) and value:
            p=Path(value)
            if p.is_absolute() and p.suffix.lower()==".pts" and p.is_file():
                return p
    except (AttributeError,OSError,ValueError):
        pass
    return DEFAULT_SOURCE


def _remember_source(project_root,path):
    root=Path(project_root)
    root.mkdir(exist_ok=True,parents=True)
    temp=root/f".viewer-settings-{uuid.uuid4().hex}.tmp"
    try:
        temp.write_text(json.dumps({"last_source":str(Path(path).resolve())},ensure_ascii=False),"utf-8")
        temp.replace(root/"viewer_settings.json")
    finally:
        temp.unlink(missing_ok=True)


def _supports_example(cloud):
    return (getattr(cloud,"fingerprint",None)==LINE10_SHA256
            and callable(getattr(cloud, "project_xyz", None)))


def _demo_frame(cloud):
    s = np.array([5., 5., 5.])
    u = np.full(3, -2.07)
    z = np.array([1.25,1.58,1.91])
    dx,dy=_DEMO_D
    x = _DEMO_O[0]+dx*s-dy*u
    y = _DEMO_O[1]+dy*s+dx*u
    ss,uu,hh=cloud.project_xyz(x,y,z)
    return float(ss[1]),float(uu[1]),float(min(hh)),float(max(hh))


def _side_wall_mask(part):
    dx,dy=_DEMO_D
    historic_u=-dy*(part["x"]-_DEMO_O[0])+dx*(part["y"]-_DEMO_O[1])
    return (historic_u>=-2.10)&(historic_u<=-1.93)


class _Latest:
    """One active operation and at most one replacement, with no calls into Tk."""

    def __init__(self, name, out):
        self.cv = threading.Condition()
        self.pending = None
        self.closed = False
        self.out = out
        self.thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self.thread.start()

    def put(self, tag, fn):
        with self.cv:
            self.pending = (tag, fn)
            self.cv.notify()

    def close(self):
        with self.cv:
            self.closed = True
            self.pending = None
            self.cv.notify()

    def _loop(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                tag, fn = self.pending
                self.pending = None
            try:
                result = fn()
                self.out.put((tag, result, None))
            except Exception as exc:
                self.out.put((tag, None, str(exc) or type(exc).__name__))
            finally:
                # The idle worker must not pin the preceding full-density
                # section or the snapshot closure after navigation.
                del fn
                result = None


def _clamp(value, lo, hi):
    return min(max(value, lo), hi)


def _interval(lo, hi, domain):
    a, b = map(float, domain)
    if not all(map(math.isfinite, (lo, hi, a, b))) or b < a:
        raise ValueError("无效的沿程范围")
    if b == a:
        return a, float(np.nextafter(b, np.inf))
    if a <= lo < hi <= b and .04 <= hi-lo <= MAX_SPAN:
        return float(lo), float(hi)
    span = min(max(abs(hi - lo), min(.04, b - a)), MAX_SPAN, b - a)
    start = _clamp(.5 * (lo + hi - span), a, b - span)
    return start, min(b, start + span)


def _editable_section(cloud, lo, hi, *, cancelled=None):
    """The same owned rows feed manual edits, 3D, comparison and SAM handoff."""
    part = cloud.section(lo,hi,cancelled=cancelled) if cancelled else cloud.section(lo,hi)
    if not cloud.is_preview and hi < cloud.s_range[1]:
        take = part["s"] < hi
        if not take.all():
            part = {k:array[take] for k,array in part.items()}
    return without_ids(part,getattr(cloud,"excluded_ids",None))


def _pixels(canvas):
    return max(16, canvas.winfo_width() - 78), max(16, canvas.winfo_height() - 62)


def _ticks(lo, hi, n):
    if hi <= lo:
        return []
    rough = (hi - lo) / max(1, n)
    scale = 10.0 ** math.floor(math.log10(rough))
    step = next(x for x in (1, 2, 5, 10) if x * scale >= rough) * scale
    return [(i * step, f"{i*step:.{max(0, -math.floor(math.log10(step)))}f}")
            for i in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


class Viewer(SideControls, SamControls):
    def __init__(self, root, source=DEFAULT_SOURCE, project_root=ROOT / "projects", *, annotation_root=None, export_root=None, cache_root=None, demo=False, performance=None):
        self.root, self.source, self.project_root = root, Path(source), Path(project_root)
        self.demo = demo
        self.cache_root = Path(cache_root) if cache_root is not None else self.project_root
        self.annotation_root = Path(annotation_root) if annotation_root is not None else self.project_root
        self.export_root = Path(export_root).resolve() if export_root is not None else self.project_root.resolve().parent / "exports"
        self.cloud = self.current_section = self.current_interval = None
        self.last_error = None
        self._closed = False
        self._events = queue.Queue()
        self._workers = {k: _Latest(k, self._events) for k in ("open", "section", "thin", "side", "cross", "sam","sam_receive","viewstats")}
        self._seq = dict.fromkeys(self._workers, 0)
        self._after = {}
        self._motion={}
        self._moving={}
        self.motion_frames=0
        self._warm_timer=None
        self._warm_stamp=None
        self._warm_direction=1
        self._raster={k:RasterCache() for k in ("side","cross")}
        self.performance=performance or get_mode(self.project_root)
        self.low_memory=economical(self.performance)
        self._bound = {"side": None, "cross": None}
        self._base = {"side": None, "cross": None}
        self._image = {}
        self._fit_on_resize=set()
        self._held = {}
        self._section_preview = None
        self.cross_detail = "awaiting"
        self.quick_preview_interval = None
        self._refine_caption = None
        self._drag = self._pan = None
        self._example = False
        self._side_init()
        self._demo = None
        self._cache_msg = ""
        self._reading = ""
        self._cancel_open = threading.Event()
        self._build()
        self.scene3d = Scene3DWindow(self)
        self.tracking = TrackingWindow(self)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._poll_timer=self.root.after(5, self._poll)
        self.load(source)
        if demo:
            self._demo_seed = "start"

    def _build(self):
        r = self.root
        suffix = "   /   练习工程" if self.demo else ""
        r.title("隧道点云标注   V5.0" + suffix)
        r.geometry(f"{min(1440,r.winfo_screenwidth()-48)}x{min(940,r.winfo_screenheight()-90)}")
        r.minsize(940, 650)
        self.src_var = tk.StringVar()
        self.state_var = tk.StringVar()
        self.range_var = tk.StringVar(value="等待点云")
        self.count_var = tk.StringVar(value="—")
        self.width_var = tk.StringVar(value="0.4")
        self.side_hint = tk.StringVar(value=SIDE_HINT)
        self.cross_hint = tk.StringVar(value="横纵等比；滚轮放大局部，拖动平移")
        self.frame_var = tk.StringVar(value="等待读取隧道方向")

        self.desk=Workbench(self)
        self.editor=Editor(self,r,self.annotation_root)
        self.workflow=Workflow(self)
        self.auto=AutoPanel(self)
        self.desk.finish()
        for key,cv in self._canvas.items():
            cv.bind("<ButtonPress-1>",lambda e,k=key:self._pointer(k,"start",e))
            cv.bind("<B1-Motion>",lambda e,k=key:self._pointer(k,"move",e))
            cv.bind("<ButtonRelease-1>",lambda e,k=key:self._pointer(k,"finish",e))
            cv.bind("<ButtonPress-3>",lambda e,k=key:self._pan_start(k,e))
            cv.bind("<B3-Motion>",lambda e,k=key:self._pan_move(k,e))
            cv.bind("<ButtonRelease-3>",lambda _:setattr(self,"_pan",None))

    def show_scene3d(self):
        self.scene3d.open()

    def _sync_scene3d(self):
        scene = getattr(self,"scene3d",None)
        if scene is not None:
            scene.sync()

    def choose_source(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择主点云 PTS",
                    initialdir=str(self.source.parent if self.source.parent.is_dir() else Path.cwd()),
                    filetypes=[("PTS 点云","*.pts")])
        if path:
            self.load(path,remember=True)

    def load(self, source, *, remember=False):
        if getattr(self,"editor",None) is not None:
            if not self.editor.allow_close(): return
            if hasattr(self,"augmentation"):
                self.augmentation.shutdown()
            if hasattr(self, "workflow"):
                if hasattr(self,"auto"):
                    self.auto.reset()
                self.tracking.reset()
                self.workflow.reset()
            self.editor.reset_source()
        self.source = path = Path(source)
        self._demo_seed = None
        self._short_tail = None
        self._cancel_warm()
        self._warm_stamp=None
        self._raster={k:RasterCache() for k in ("side","cross")}
        self._warm_direction=1
        self.cloud = self.current_section = self.current_interval = None
        self._section_preview = self.quick_preview_interval = None
        self.cross_detail="awaiting"
        self._refine_caption=None
        self.last_error = None
        self._preview_navigated=False
        self._remember_selected=remember
        self._example = False
        self._side_init()
        self.sync_side_hints()
        self._demo=None
        self._reading=""
        self.side_hint.set(SIDE_HINT)
        self.frame_var.set("等待读取隧道方向")
        self.example_button.state(["disabled"])
        self._cancel_open.set()
        self.direction_button.state(["disabled"])
        self._cancel_open = cancel = threading.Event()
        for k in self._seq:
            # A return belongs to an explicit user request. Its worker must
            # deliver a rejection/ACK even when the source changes meanwhile.
            if k!="sam_receive":
                self._seq[k] += 1
        epoch = self._seq["open"]
        self._bound = {"side":None,"cross":None}
        self._base = {"side":None,"cross":None}
        self._pan=self._drag=None
        if path == DEFAULT_SOURCE and not self.demo and not path.is_file():
            self.src_var.set("未打开点云")
            self.state_var.set("点击「打开」或按 Ctrl+O 选择 PTS 点云。")
            self.range_var.set("等待点云")
            for k in self._canvas:
                self._empty(k, "打开 PTS 点云后开始标注")
            return
        for k in self._canvas:
            self._empty(k,"正在打开点云…")
        self.src_var.set(path.name)
        self.range_var.set("正在打开"); self.count_var.set("—")
        self.state_var.set("检查源文件与本地缓存…"); self.progress["value"]=0
        def notify(f, msg):
            if cancel.is_set():
                raise InterruptedError("已停止打开")
            self._events.put((("progress",epoch),(float(f), str(msg)),None))
        def preview(sample):
            if cancel.is_set():
                raise InterruptedError("已停止打开")
            self._events.put((("preview",epoch),sample,None))
        root=getattr(self,"project_root",ROOT/"projects")
        cache_root=getattr(self,"cache_root",root)
        project=getattr(self,"annotation_root",root)
        def open_project():
            from .review import ReviewStore
            cloud=open_cloud(path,cache_root,progress=notify,preview=preview)
            if cancel.is_set():
                raise InterruptedError()
            try:
                notify(1.,"正在核对已保存标签和复核记录…")
                store=ReviewStore(project,cloud.fingerprint,cloud.count)
                if cancel.is_set():
                    raise InterruptedError()
                store.bind(cloud)
                if cancel.is_set():
                    raise InterruptedError()
                AutoPanel.filter_sample(cloud)
            except InterruptedError:
                raise
            except (ValueError,OSError,RuntimeError,MemoryError) as exc:
                store=ValueError(str(exc) or "无法载入历史标注")
            return cloud,store
        self._workers["open"].put(("open",epoch),open_project)

    def _activate(self, cloud, is_preview, store=None):
        old, interval, section=self.cloud,self.current_interval,self.current_section
        same_frame=old is not None and getattr(old,"alignment",None)==getattr(cloud,"alignment",None)
        was_example=self._example
        keep_side=(same_frame and self._bound["side"] is not None and self._bound["side"]!=self._base["side"])
        self.cloud=cloud
        self.direction_button.state(["!disabled"])
        self._demo=None
        if _supports_example(cloud):
            self._demo=_demo_frame(cloud)
            self.example_button.state(["!disabled"])
        else:
            self.example_button.state(["disabled"])
        self._cache_msg=("抽样预览 · 后台继续加载" if is_preview else
                         "已复用本地缓存并更新方向索引" if cloud.cache_hit and not getattr(cloud,"alignment_cache_hit",True)
                         else "已复用本地缓存" if cloud.cache_hit else "全密度缓存已就绪")
        if not is_preview:
            self.progress["value"]=100
        ed=getattr(self,"editor",None)
        if not is_preview and hasattr(cloud,"section_files"):
            cloud._viewer_sections=SectionCache(self.low_memory)
        saved=ed.attach(cloud,store=store) if ed is not None and not is_preview and store is not None else (
            ed.attach(cloud) if ed is not None and not is_preview else None)
        if not is_preview and hasattr(self, "workflow") and ed.store is not None:
            try:
                saved=self.workflow.attached()
                if hasattr(self,"auto"):
                    self.auto.attached()
            except (ValueError, OSError, RuntimeError) as exc:
                ed.store_error=f"审核记录无法载入，已停止编辑。{exc}"
                ed.store=None
                ed.instructions()
                saved=None
        self.src_var.set(f"{self.source.name}   ·   {cloud.count:,} 个原始点"
                         + ("（抽样浏览中）" if is_preview else ""))
        self.state_var.set(self._cache_msg)
        # Preserve the physical location on promotion, even when the preview
        # fitted a slightly different coordinate frame. No sampled point IDs
        # or rendered pixels are reused in the final section.
        if old is not None and interval is not None:
            a,b=interval
            if not same_frame and section is not None and len(section["s"]):
                idx=np.argmin(abs(section["s"]-(a+b)/2))
                xx,yy,zz=(section[k][idx:idx+1] for k in ("x","y","z"))
                new_s=float(cloud.project_xyz(xx,yy,zz)[0][0])
                delta=new_s-float(section["s"][idx])
                a,b=a+delta,b+delta
            elif not same_frame and getattr(self,"_preview_navigated",False):
                # A new section may still be queued or have no sampled points.
                # Project the physical centre of its old normal plane instead.
                from .alignment import frame_at
                old_mid=.5*(a+b)
                anchor=frame_at(old.alignment,old_mid)[0]
                new_s=float(cloud.project_xyz(*(np.asarray([v]) for v in anchor))[0][0])
                a,b=a+new_s-old_mid,b+new_s-old_mid
        else:
            center=(self._demo[0] if self._demo else 5. if self.source==DEFAULT_SOURCE
                    else float(np.median(cloud.overview[0])) if len(cloud.overview[0])
                    else (cloud.s_range[0]+cloud.s_range[1])/2)
            if not (cloud.s_range[0]<=center<=cloud.s_range[1]):
                center=(cloud.s_range[0]+cloud.s_range[1])/2
            a,b=center-.2,center+.2
        if old is not None and not same_frame and getattr(self,"_side_camera",None):
            # A newly fitted frame may replace raw Z with height relative to the
            # tunnel centre. Preserve magnification but re-centre height on the data.
            cx,_,scale=self._side_camera
            self._side_camera=cx,None,scale
        if not keep_side:
            self._bound["side"]=self._base["side"]=None
        if saved is not None and (old is None or (getattr(old,"is_preview",False)
                                                  and not getattr(self,"_preview_navigated",False))):
            a,b=saved
            was_example=False
        if not is_preview and self._demo and getattr(self,"_demo_seed",None)=="start" and not self._preview_navigated:
            if self.demo=="auto":
                self.set_interval(14.65,15.05,automatic=True)
            else:
                center=self._demo[0]
                self.set_interval(center-.2,center+.2,example=True,automatic=True)
            self._demo_seed=self._seq["section"]
        elif was_example and self._demo:
            self.set_interval(a,b,example=True,automatic=True)
        else:
            self.set_interval(a,b,keep_view=same_frame,automatic=True)
        self._schedule("side",0)

    def _frame_status(self):
        if self.cloud is None or self.current_interval is None:
            return
        model=getattr(self.cloud,"alignment",{})
        fitted=model.get("status")=="fitted"
        if not fitted:
            self.frame_var.set("方向估计不足  ·  参考坐标，保留原高 Z")
            return
        text="沿隧道中心线展开  ·  横断面垂直于当地走向"
        support=model.get("quality",{}).get("support_s")
        if support is not None and len(support)==2:
            lo,hi=self.current_interval
            if lo<support[0] or hi>support[1]:
                text="端部数据稀疏  ·  使用邻近断面方向延伸"
        self.frame_var.set(text)

    def show_direction(self):
        if self.cloud is None or self.current_interval is None:
            return
        from .alignment import frame_at
        model=self.cloud.alignment
        s=sum(self.current_interval)/2
        _,tangent,_,_=frame_at(model,s)
        tx,ty,tz=map(float,tangent)
        angle=math.degrees(math.atan2(ty,tx))%360
        pitch=math.degrees(math.atan2(tz,math.hypot(tx,ty)))
        lines=[model["method"], f"当前区段中心沿程 s = {s:.3f}",
               f"截面法向（源 XYZ） = ({tx:.5f}, {ty:.5f}, {tz:.5f})",
               f"平面方向 {angle:.2f}°（从源 X 正轴向 Y 正轴计）",
               f"沿程仰角 {pitch:+.2f}°"]
        support=model.get("quality",{}).get("support_s",[])
        if model.get("status")=="fitted":
            if len(support)==2:
                lines.append(f"有断面观测支撑的沿程范围为 {support[0]:.2f} 至 {support[1]:.2f}。")
            lines.extend(["","s 沿拟合中心线增加。u、h 在与走向正交的截面内取值，",
                          "h 相对中心线，向上为正。原始高程 Z 保留不变。",
                          "面向沿程增加的方向，+u 为隧道左侧，−u 为右侧。",
                          "侧视详图与右侧横断面均横纵等比。全段概览的纵横刻度独立。"])
        else:
            lines.append("本段方向依据不足，暂用参考水平轴，高度保留原始 Z。")
        if self.cloud.is_preview:
            lines.append("当前为抽样预览，待全量数据校验完成后复核。")
        messagebox.showinfo("当前区段的截取方向","\n".join(lines),parent=self.root)

    def _poll(self):
        self._poll_timer=None
        if self._closed:
            return
        exporter = getattr(getattr(self,"editor",None),"exporter",None)
        if exporter is not None:
            exporter.poll()
        if hasattr(self,"workflow"):
            self.workflow.poll()
        if hasattr(self,"auto"):
            self.auto.poll()
        self._poll_sam_windows()
        for _ in range(192):
            try:
                (k, seq), payload, err = self._events.get_nowait()
            except queue.Empty:
                break
            if k=="warm":
                continue  # Only the explicit section request may publish rows.
            if k in ("side","cross") and not err and payload[5]=="motion":
                # Intermediate frames may trail the pointer by a few ms. Paint
                # only during this gesture. Never replace the requested camera.
                if getattr(self,"_moving",{}).get(k) is payload[8]:
                    ppm,b,_,w,h=payload[:5]
                    self._paint(k,ppm,b,w,h)
                    self.editor.paint_bounds.pop(k,None)
                    cv=self._canvas[k]
                    cv.create_rectangle(63,22,143,45,fill="#163b45",outline="#286662")
                    cv.create_text(103,33,text="交互预览",fill=BAND,font=(FONT,-12))
                    self.motion_frames+=1
                continue
            if seq != self._seq["open" if k in ("progress","preview") else k]:
                continue
            if k=="viewstats":
                if not err:
                    self.workflow.receive_stats(*payload)
                continue
            if k=="sam_receive":
                self._sam_return_ready(payload,err)
                if self._closed:return
            elif k=="sam":
                self._sam_ready(err)
            elif k=="progress":
                self.progress["value"] = 100*_clamp(payload[0],0,1)
                self._reading=payload[1]
                self.state_var.set(("抽样预览可浏览  ·  " if getattr(self.cloud,"is_preview",False) else "")+self._reading)
            elif k=="preview":
                self._activate(payload,True)
            elif k=="thin":
                # Optional cache preview. It never supplies source IDs, full
                # section counts or XYZ to tools that expect a validated slice.
                if (not err and self.current_section is None and payload is not None
                        and len(payload["u"])):
                    self._section_preview=payload
                    self._schedule("cross",0)
                    if self._active_side_mode() not in ("overview","example"):
                        self._schedule("side",0)
            elif err:
                self.last_error = err
                if k=="section":
                    self._failed_section=(self._seq["open"],self._seq["section"],err)
                elif k=="cross" and self.current_section is not None:
                    self._failed_full_cross=(self._seq["open"],self._seq["section"],seq,err)
                self.state_var.set(f"操作失败  ·  {err}")
                self._empty("cross" if k=="section" else ("side" if k=="open" else k), "无法完成操作，请查看底部提示")
                if k=="open":
                    # A partial preview must not masquerade as a validated
                    # cloud if a later row or declared total fails validation.
                    for name in ("section","thin","side","cross"):
                        self._seq[name]+=1
                    self.cloud=self.current_section=self.current_interval=None
                    self._bound={"side":None,"cross":None}
                    self._empty("cross","可重新选择 PTS"); self.range_var.set("打开失败")
                    self.frame_var.set("源数据未能完成校验"); self.count_var.set("—")
                    self.src_var.set(self.source.name)
                    self.example_button.state(["disabled"])
                    self.direction_button.state(["disabled"])
                elif k=="section":
                    self._seq["thin"]+=1; self._seq["cross"]+=1
                    self._section_preview=None
                    self.cross_detail="awaiting"
                    self.count_var.set("区段读取失败")
                    if self._active_side_mode()!="overview":
                        self._seq["side"]+=1
                        self._empty("side","无法读取当前区段")
                if k in ("open","section"):
                    self._sync_scene3d()
            elif k=="open":
                if isinstance(payload,tuple):
                    self._activate(payload[0],False,payload[1])
                else:
                    self._activate(payload,False)
                if self._remember_selected:
                    try:
                        _remember_source(self.project_root,self.source)
                    except OSError:
                        self._cache_msg+="（未能保存最近文件）"
                    self._remember_selected=False
            elif k=="section":
                self._seq["thin"]+=1
                self._section_preview=None
                if self.cross_detail=="section_preview" and "cross" in self._image:
                    # Preserve the displayed preview until the new bitmap is
                    # painted, without exposing it as a ready full image.
                    self._held["cross"]=self._image.pop("cross")
                labels=None
                if isinstance(payload,tuple):
                    payload,labels=payload
                self.current_section=payload
                self._sync_sam()
                n=len(payload["s"])
                preview=getattr(self.cloud,"is_preview",False)
                ed=getattr(self,"editor",None)
                if not preview and ed is not None:
                    if labels is not None:
                        ed.full_section(payload,labels)
                    else:
                        ed.full_section(payload)
                self._sync_scene3d()
                if self._active_side_mode()!="overview" or (ed is not None and ed.labels is not None):
                    self._schedule("side",0)
                self.count_var.set(f"样本内  {n:,} 点" if preview else f"区段内  {n:,} 点")
                self.state_var.set(("抽样预览可浏览  ·  "+self._reading) if preview else
                                   f"{self._cache_msg}   ·   区段计数包含全密度原点，坐标采用源单位。")
                if self._example:
                    self.state_var.set(f"{self._cache_msg}   ·   左图只显示示例侧壁带，右图放大同一断面。点击“全段”返回。")
                    self._schedule("side",0)
                if self.cross_detail=="section_preview":
                    self._refine_caption=(self.count_var.get(),self.state_var.get())
                    self.count_var.set("区段抽样预览 · 正在精化")
                    self.state_var.set("全密度点已读取，正在绘制当前区段。")
                self._schedule("cross",0)
            else:
                ppm, bounds, base, w, h, detail, *extra = payload
                if not self._canvas[k].winfo_exists():
                    continue
                self._stop_motion(k)
                self._base[k], self._bound[k] = base, bounds
                if k=="side":
                    self._side_count=extra[0] if extra else None
                    if self._active_side_mode()!="overview" and detail=="full":
                        self._remember_side_camera(bounds,w,h)
                    self.sync_side_hints()
                elif self._example:
                    self._demo_extent=extra[1] if len(extra)>1 else None
                self._paint(k, ppm, bounds, w, h)
                if detail=="full" and hasattr(self,"auto"):
                    self.auto.painted(k)
                ed=getattr(self,"editor",None)
                if detail!="full" and ed is not None:
                    ed.paint_bounds.pop(k,None)
                if k=="cross":
                    self._cross_full_paint=(self.current_section,bounds,w,h) if detail=="full" else None
                if k=="side" and self._side_count==0:
                    self._canvas[k].create_text(58+w/2,18+h/2,text="所选壁带内没有点\n可重新框取，或切换到本段全宽",
                                                justify="center",fill=TICK,font=(FONT,10),tags="empty-band")
                if k=="side" and detail in ("file_preview","section_preview") and self._active_side_mode()!="overview":
                    self._canvas[k].create_text(64,24,anchor="nw",text="抽样预览 · 正在精化",fill=BAND,font=(FONT,9))
                if k=="cross":
                    self.cross_detail=detail
                    if detail=="full" and hasattr(self,"_warm_stamp"):
                        self._plan_warm()
                    if detail=="full" and getattr(self,"_demo_seed",None)==self._seq["section"]:
                        self._demo_seed=None
                        if self.demo=="auto":
                            self.auto.run(lambda:self.auto.start(FACILITIES))
                        else:
                            self.workflow.run(self._select_demo_pipe)
                    if detail=="full" and hasattr(self,"workflow") and self.workflow.pending is not None:
                        self.workflow.run(self.workflow.section_ready)
                    if detail=="section_preview":
                        self.quick_preview_interval=self.current_interval
                        self.count_var.set("区段抽样预览 · 正在精化")
                        self.state_var.set("已显示当前区段的抽样断面，正在后台读取全密度点。")
                    elif detail=="full" and self._refine_caption is not None:
                        count,state=self._refine_caption
                        self.count_var.set(count); self.state_var.set(state)
                        self._refine_caption=None
        if not self._closed:
            if hasattr(self,"workflow") and not getattr(self,"_moving",None):
                self.workflow.update_view()
            self._poll_timer=self.root.after(12,self._poll)

    def set_interval(self, lo, hi, *, example=False, keep_view=False, automatic=False,discard_accepted=False,exact=False):
        if self.cloud is None:
            return
        if exact and not (self.cloud.s_range[0] <= lo < hi <= self.cloud.s_range[1] and hi-lo <= MAX_SPAN+1e-9):
            raise ValueError("原任务沿程已超出本点云，无法恢复。")
        ed=getattr(self,"editor",None)
        old_mode=self._active_side_mode()
        old_interval=self.current_interval
        if ed is not None:
            if not discard_accepted and not ed.allow_leave():
                if self.current_interval: self.width_var.set(f"{self.current_interval[1]-self.current_interval[0]:.3f}".rstrip("0").rstrip("."))
                self._show_interval()
                return
            had_overlay=ed.labels is not None or ed.n
            ed.reset_section()
            if had_overlay:
                self._schedule("side",0)
        if (not automatic and old_mode!="overview" and self._side_camera is None
                and self._bound["side"] and "side" in self._image):
            # The user may navigate before a full raster replaces the preview.
            # Their explicit interval change should preserve the scale on screen.
            image=self._image["side"]
            self._remember_side_camera(self._bound["side"],image.width(),image.height())
        was_example=self._example
        self._example=example
        if example or was_example:
            self.side_mode="example" if example else "overview"
            self.side_region=None
        a,b=(float(lo),float(hi)) if exact else _interval(lo,hi,self.cloud.s_range)
        if old_mode!="overview" or self._active_side_mode()!="overview":
            if old_mode!=self._active_side_mode():
                self._side_camera=None
            elif old_interval and self._side_camera is not None:
                cx,cy,scale=self._side_camera
                # Follow the section centre, not its left edge. Changing only
                # the width then leaves the same object at the same scale.
                mid=(a+b)/2
                cx=mid+(cx-sum(old_interval)/2)
                if not a<=cx<=b and not math.isclose(b-a,old_interval[1]-old_interval[0]):
                    cx=mid
                self._side_camera=cx,cy,scale
            self._bound["side"]=self._base["side"]=None
            self._side_count=None
            self._seq["side"]+=1
            self._empty("side","正在读取区段详图…" if not was_example or example else "正在更新侧视…")
        self._cancel_pick()
        if ed is not None: ed.sync_hints()
        if self.cloud.is_preview and not automatic and (
                self.current_interval is None or (a,b)!=self.current_interval):
            self._preview_navigated=True
        if old_interval and (a,b)!=old_interval:
            # Only an actual backward step predicts another one. A jump to
            # a specific location normally starts a new forward review.
            self._warm_direction=-1 if b==old_interval[0] else 1
        self.current_interval=a,b
        self._frame_status()
        self.width_var.set(f"{b-a:.3f}".rstrip("0").rstrip("."))
        self.range_var.set(f"s   {a:.2f}  至  {b:.2f}")
        self.count_var.set("读取区段中…")
        self.current_section=None
        self._sync_scene3d()
        self._sync_sam()
        self._section_preview=self.quick_preview_interval=None
        self.cross_detail="awaiting"
        self._refine_caption=None
        self._seq["section"]+=1; self._seq["cross"]+=1; self._seq["thin"]+=1
        if not keep_view or was_example!=example:
            self._base["cross"]=self._bound["cross"]=None
        self._pan=None
        self._wait_for_section()
        self._show_interval()
        cloud=self.cloud
        fetch_preview=getattr(cloud,"section_preview",None)
        if not cloud.is_preview and callable(fetch_preview):
            self._workers["thin"].put(("thin",self._seq["thin"]),lambda:fetch_preview(a,b))
        seq=self._seq["section"]
        pool=getattr(cloud,"_viewer_sections",None)
        if pool is not None:
            self._cancel_warm()
            store=getattr(ed,"store",None)
            def read():
                def obsolete():
                    return self._closed or self.cloud is not cloud or self._seq["section"]!=seq
                part=pool.read(cloud,a,b,_editable_section,obsolete)
                if store is None or obsolete():
                    return part
                revision,values=store.get_snapshot(part["id"])
                return part,(store,revision,values if values.any() else None)
        else:
            def read():
                return _editable_section(cloud,a,b)
        self._workers["section"].put(("section",seq),read)
        if was_example and not example:
            self._schedule("side",0)
        return True

    def change_performance(self,mode):
        self.performance=mode
        self.low_memory=economical(mode)
        self._cancel_warm()
        self._warm_stamp=None
        self._raster={k:RasterCache() for k in ("side","cross")}
        pool=getattr(self.cloud,"_viewer_sections",None)
        if pool is not None:
            pool.set_budget(self.low_memory)
        if self.current_interval:
            self._schedule("side",0)
            self._schedule("cross",0)
        if hasattr(self,"scene3d"):
            self.scene3d.sync(force=True)
        try:
            save_mode(self.project_root,mode)
            msg="低内存 · 关闭预读，限制区段缓存和三维显示点数" if self.low_memory else "均衡 · 按需缓存，空闲时预读相邻段"
            self.state_var.set(msg+"。精标使用完整区段。")
        except OSError:
            self.state_var.set("已切换显示模式，本次无法记住设置。")

    def _cancel_warm(self):
        if getattr(self,"_warm_timer",None) is not None:
            self.root.after_cancel(self._warm_timer)
            self._warm_timer=None

    def _plan_warm(self):
        cloud=self.cloud
        pool=getattr(cloud,"_viewer_sections",None)
        seq=self._seq["section"]
        if not pool or self.low_memory or self._warm_stamp==seq or self._example:
            return
        self._warm_stamp=seq
        self._cancel_warm()
        a,b=self.current_interval
        lo,hi=cloud.s_range
        next_range=(b,min(hi,b+(b-a))) if self._warm_direction>0 else (max(lo,a-(b-a)),a)
        if next_range[0]>=next_range[1] or not pool.prefetch_ok(cloud,*next_range):
            return

        def cancelled():
            return (self._closed or self.low_memory or self.cloud is not cloud or
                    self._seq["section"]!=seq and self.current_interval!=next_range)
        def submit():
            self._warm_timer=None
            if (cancelled() or self.auto.worker or self.auto.active or self._moving
                    or self._seq["section"]!=seq or self.editor._drawing() or self.editor.n):
                return
            def warm():
                # This runs on the same serial worker as real reads. If the
                # operator steps here during prefetch, reuse the in-flight read.
                pool.read(cloud,*next_range,_editable_section,cancelled,warm=True)
                return None
            self._workers["section"].put(("warm",seq),warm)
        self._warm_timer=self.root.after(550,submit)

    def show_pipe_example(self):
        if self._demo and not self.example_button.instate(["disabled"]):
            center=self._demo[0]
            if self.set_interval(center-.2,center+.2,example=True):
                self.fit_side()

    def _select_demo_pipe(self):
        """Seed the practice project once, using the original point in this actual frame."""
        from .selection import circle_mask
        e=self.editor
        if (not self.demo or not _supports_example(self.cloud) or not self._example
                or not e._state_ready() or e.n or e._drawing() or self.workflow.pending is not None):
            return
        rows=np.flatnonzero(e.part["id"]==29746136)
        if len(rows)!=1:
            raise ValueError("找不到邻管示例锚点，请手工选择。")
        i=rows[0]
        hit=circle_mask(e.part,(e.part["u"][i],e.part["h"][i]),.065,self.current_interval)
        e.set_mode("box")
        e.set_class(1)
        e.set_op("replace")
        e.accept_mask(hit)
        e.set_op("add")
        e.hint.set("练习工程已预选上管。点“向前追踪 · 试用”逐段查看，练习标签与正式工程分开保存。")

    def step(self, direction):
        if self.current_interval:
            a,b=self.current_interval
            if (direction>0 and b>=self.cloud.s_range[1]) or (direction<0 and a<=self.cloud.s_range[0]):
                self.state_var.set("已到点云边界。")
                return
            span=b-a
            previous=getattr(self,"_short_tail",None)
            if previous and previous[0]==self.current_interval and previous[1]==-direction:
                span=previous[2]
            lo,hi=self.cloud.s_range
            target = (b,min(hi,b+span)) if direction>0 else (max(lo,a-span),a)
            if self.set_interval(*target,example=self._example,keep_view=True,exact=True):
                self._short_tail = (target,direction,span) if target[1]-target[0] < span-1e-10 else None

    def _width_changed(self, event=None):
        if self.current_interval:
            c=sum(self.current_interval)/2; half=float(self.width_var.get())/2
            self.set_interval(c-half,c+half,example=self._example,keep_view=True)

    def _empty(self,k,text):
        self._stop_motion(k)
        cv=self._canvas[k]; cv.delete("all")
        cv.create_text(max(60,cv.winfo_width()/2), max(60,cv.winfo_height()/2),
                       text=text, fill=TICK, font=(FONT,11), tags="empty")
        self._image.pop(k,None)
        self._held.pop(k,None)
        if k=="cross":
            self._cross_full_paint=None
        ed=getattr(self,"editor",None)
        if ed is not None:
            ed.paint_bounds.pop(k,None)

    def _wait_for_section(self):
        self._stop_motion("cross")
        self._cross_full_paint=None
        # Retain the old plot (clearly marked) instead of flashing an empty
        # canvas on every click. It is not published as the new image.
        k="cross"
        if k in self._image:
            self._held[k]=self._image.pop(k)
        if k in self._held:
            cv=self._canvas[k]; cv.delete("wait")
            cv.create_rectangle(65,23,204,50,fill=INK,outline=BORDER,tags="wait")
            cv.create_text(133,36,text="正在切换区段…",fill="#ffffff",font=(FONT,9),tags="wait")
        else:
            self._empty(k,"正在读取区段…")

    def _schedule_camera(self,k):
        if (not hasattr(self,"_motion") or k not in self._image or
                self.current_section is None or self.cloud.is_preview):
            self._schedule(k,12)
            return
        # Do not debounce all work until the last motion. Bound preview events
        # while the wheel/pointer is moving, and refine at rest.
        self._seq[k]+=1
        token=self._moving.setdefault(k,object())
        self.editor.paint_bounds.pop(k,None)
        if k=="cross":
            self._cross_full_paint=None
        if k not in self._motion:
            def intermediate():
                self._motion.pop(k,None)
                if self._moving.get(k) is token:
                    self._render(k,moving=token)
            self._motion[k]=self.root.after(14,intermediate)
        if k in self._after:
            self.root.after_cancel(self._after.pop(k))
        self._after[k]=self.root.after(110,lambda:self._render(k))

    def _stop_motion(self,k):
        if k in getattr(self,"_motion",{}):
            self.root.after_cancel(self._motion.pop(k))
        getattr(self,"_moving",{}).pop(k,None)

    def _schedule(self,k,delay=15):
        self._stop_motion(k)
        if self._closed:
            return
        self._seq[k]+=1
        if k in self._after:
            self.root.after_cancel(self._after.pop(k))
        self._after[k]=self.root.after(delay,lambda:self._render(k))

    def _view_resized(self,k):
        cv = self._canvas[k]
        if cv.find_withtag("empty"):
            cv.coords("empty", cv.winfo_width()/2, cv.winfo_height()/2)
        # _world uses the current canvas size. Do not accept a drag against
        # an image still drawn at its previous pixel scale.
        self.editor.paint_bounds.pop(k,None)
        if self.editor.drag is not None and self.editor.drag[0]==k:
            self.editor.drag=None
            self.editor.refresh()
            self._canvas[k].delete("moving-shape")
        if k=="cross" and self._band_drag:
            self._cancel_pick()
        self._pan=self._drag=None
        if k=="side" and self._active_side_mode()!="overview":
            # Until the new raster arrives, screen coordinates belong to the
            # old canvas. Keep the camera, discard only those pixel bounds.
            self._bound[k]=None
        self._schedule(k,90)

    def _remember_side_camera(self,b,w,h):
        self._side_camera=((b[0]+b[1])/2,(b[2]+b[3])/2,view_scale(b,w,h))

    def _render(self,k,moving=None):
        if moving is None:
            self._after.pop(k,None)
        if self._closed:
            return
        example=self._example
        detail="file_preview" if getattr(self.cloud,"is_preview",False) else "full"
        ed=getattr(self,"editor",None)
        mode=self._active_side_mode()
        local_side=mode!="overview"
        region=getattr(self,"side_region",None)
        width=self._wall_width()
        part=None
        if k=="side" and local_side:
            part=self.current_section
            if part is None and not example:
                part=self._section_preview
                detail="section_preview"
            if part is None: return
            x,y=part["s"],part["h"]
        elif k=="side" and self.cloud is not None:
            x,y=self.cloud.overview
        elif k=="cross" and self.current_section is not None:
            part=self.current_section
            x,y=part["u"],part["h"]
        elif k=="cross" and self._section_preview is not None:
            x,y=self._section_preview["u"],self._section_preview["h"]
            detail="section_preview"
        else:
            return
        if not len(x):
            self._empty(k,"抽样中暂未命中该区段，后台仍在加载" if self.cloud.is_preview else "该区段没有点，请移动或拓宽选区")
            return
        w,h=_pixels(self._canvas[k])
        bounds,base=self._bound[k],self._base[k]
        domain=self.cloud.s_range
        demo=self._demo
        overlay=ed.overlay_snapshot() if ed is not None and detail=="full" else None
        current_interval=self.current_interval
        side_camera=self._side_camera
        # Keep an auto-fit responsive. An explicit zoom or pan owns that view
        # until the operator requests another fit.
        follow=None
        if (k in getattr(self,"_fit_on_resize",()) and (k=="cross" or local_side)
                and ed.n and ed.part is part and self.auto.active and detail=="full"):
            image=self._image.get(k)
            if image and (image.width(),image.height())!=(w,h):
                follow=ed.candidate
        cache=self._raster[k]
        economical_mode=self.low_memory
        # These values depend on the section's immutable point arrays, never
        # on an in-progress selection. One entry per pane keeps the cost bounded.
        layout=(mode if k=="side" else "cross",region if k=="side" else None,
                width,example,current_interval if local_side and k=="side" else None,w,h,detail)
        def prepare():
            mask=None
            demo_extent=None
            if k=="side" and local_side:
                mask=_side_wall_mask(part) if example else wall_mask(part,mode,region,width)
            if example and k=="side":
                _,_,lo,hi=demo
                s0,s1=current_interval
                pad=(s1-s0)*.05
                newbase=(s0-pad,s1+pad,lo,hi)
            elif example:
                ss,uu,lo,hi=demo
                half=(hi-lo)/2*(w-1)/(h-1)
                newbase=(uu-half,uu+half,lo,hi)
                if detail=="full":
                    selected=_side_wall_mask(part)
                    if selected.any():
                        us,hs=x[selected],y[selected]
                        demo_extent=float(us.min()),float(us.max()),float(hs.min()),float(hs.max())
            elif k=="side" and local_side:
                wall=wall_bounds(mode,region,width)
                newbase=side_fit_bounds(part,current_interval,mask,wall)
            else:
                newbase=fit_bounds(x,y,w,h,equal=(k=="cross"))
            if k=="side" and not example and not local_side:
                newbase=(min(newbase[0],domain[0]),max(newbase[1],domain[1]),*newbase[2:])
            n=None
            if k=="side" and local_side:
                newbase=equal_fit(newbase,w,h)
                n=len(x) if mask is None else int(np.count_nonzero(mask))
            return newbase,mask,n,demo_extent

        def job():
            newbase,mask,n,demo_extent=cache.prepare(x,y,layout,prepare)
            if k=="side" and local_side:
                if side_camera is None:
                    b=newbase
                else:
                    cx,cy,scale=side_camera
                    if cy is None: cy=(newbase[2]+newbase[3])/2
                    b=metric_bounds(cx,cy,scale,w,h)
            elif bounds is None or base is None or bounds==base:
                b=newbase
            else:
                b=bounds
                if k=="cross":
                    cx=(b[0]+b[1])/2; span=(b[3]-b[2])*(w-1)/(h-1)
                    b=(cx-span/2,cx+span/2,b[2],b[3])
            if follow is not None:
                b=fit_bounds(x[follow],y[follow],w,h,equal=True)
            axis="s" if k=="side" else "u"
            xx,yy,ink=x,y,overlay
            if moving is not None:
                xx,yy,mask,ink=sampled_view(x,y,mask,overlay,axis,60000 if economical_mode else 140000)
            ppm=cache.draw(xx,yy,w,h,b,mask,overlay=ink,axis=axis,low_memory=economical_mode,
                           temporary=moving is not None)
            return ppm,b,newbase,w,h,"motion" if moving is not None else detail,n,demo_extent,moving
        self._workers[k].put((k,self._seq[k]),job)

    def _paint(self,k,ppm,b,w,h):
        cv=self._canvas[k]; cv.delete("all")
        self._held.pop(k,None)
        photo=tk.PhotoImage(master=cv,data=ppm,format="PPM")
        self._image[k]=photo
        cv.create_image(58,18,image=photo,anchor="nw")
        x0,y0=58,18
        cv.create_rectangle(x0-1,y0-1,x0+w,y0+h,outline="#526b7a")
        for val,label in _ticks(b[0],b[1],max(2,w//82)):
            px=x0+(val-b[0])/(b[1]-b[0])*(w-1)
            cv.create_line(px,y0+h,px,y0+h+4,fill=TICK)
            cv.create_text(px,y0+h+13,text=label,fill=TICK,font=("Consolas",9))
        for val,label in _ticks(b[2],b[3],max(2,h//66)):
            py=y0+(b[3]-val)/(b[3]-b[2])*(h-1)
            if py < 30:
                continue
            cv.create_line(x0-4,py,x0,py,fill=TICK)
            cv.create_text(x0-7,py,text=label,anchor="e",fill=TICK,font=("Consolas",9))
        fitted=getattr(self.cloud,"alignment",{}).get("status")=="fitted"
        cv.create_text(8,7,anchor="nw",text="高度 h" if fitted else "原高 Z",fill=TICK,font=(FONT,-11))
        xlabel="断面横距 u（横纵等比）"
        if k=="side":
            if self._active_side_mode()=="overview":
                xlabel="沿程 s 向右增大（概览纵横刻度独立）"
            else:
                xlabel=f"沿程 s →   等比   ·   100 px = {100*view_scale(b,w,h):.3g} 源单位"
        cv.create_text(x0+w/2,y0+h+31,text=xlabel,
                       fill=TICK,font=(FONT,9))
        if k=="side":
            self._show_interval()
        else:
            self._draw_wall(cv,b,w,h)
        ed=getattr(self,"editor",None)
        if ed is not None:
            ed.paint_bounds[k]=b
            ed.show_shapes(k)

    def _show_interval(self,temporary=None):
        cv=self.side_canvas; cv.delete("band")
        if self._active_side_mode()!="overview" or self._bound["side"] is None or self.current_interval is None:
            return
        xmin,xmax,*_=self._bound["side"]; w,h=_pixels(cv)
        a,b=temporary or self.current_interval
        if a>xmax or b<xmin:
            return
        px=lambda s:58+(_clamp(s,xmin,xmax)-xmin)/(xmax-xmin)*(w-1)
        p,q=px(a),px(b)
        cv.create_rectangle(p,18,max(q,p+1),18+h,outline=BAND,width=2,tags="band")
        cv.create_line(p,20,max(q,p+1),20,fill=BAND,width=5,tags="band")

    def _world(self,k,px,py):
        x0,x1,y0,y1=self._bound[k]; w,h=_pixels(self._canvas[k])
        return (x0+_clamp((px-58)/(w-1),0,1)*(x1-x0),
                y1-_clamp((py-18)/(h-1),0,1)*(y1-y0))

    def _pointer(self,k,action,e):
        if self._picking_band:
            if k=="cross":
                self._pick_pointer(action,e)
            return "break"
        if getattr(self.editor,action)(k,e): return "break"
        if k=="side" and self._active_side_mode()=="overview":
            return {"start":self._side_down,"move":self._side_move,"finish":self._side_up}[action](e)
        if action=="start": return self._pan_start(k,e)
        if action=="move": return self._pan_move(k,e)
        self._pan=None

    def _side_down(self,e):
        if self._bound["side"] and self.cloud is not None:
            self._drag=(e.x,self._world("side",e.x,e.y)[0])

    def _side_move(self,e):
        if self._drag and self._bound["side"]:
            x=self._world("side",e.x,e.y)[0]
            self._show_interval(_interval(self._drag[1],x,self.cloud.s_range))

    def _side_up(self,e):
        if self._drag and self._bound["side"] and self.current_interval:
            sx,a=self._drag; self._drag=None; b=self._world("side",e.x,e.y)[0]
            if abs(e.x-sx)<4:
                half=(self.current_interval[1]-self.current_interval[0])/2
                self.set_interval(b-half,b+half)
            else:
                self.set_interval(a,b)

    def _pan_start(self,k,e):
        if self._bound[k] and not self._picking_band:
            self._pan=(k,e.x,e.y,self._bound[k])

    def _pan_move(self,k,e):
        if self._pan and self._pan[0]==k:
            getattr(self,"_fit_on_resize",set()).discard(k)
            _,px,py,b=self._pan; w,h=_pixels(self._canvas[k])
            dx=(px-e.x)*(b[1]-b[0])/(w-1); dy=(e.y-py)*(b[3]-b[2])/(h-1)
            self._bound[k]=(b[0]+dx,b[1]+dx,b[2]+dy,b[3]+dy)
            if k=="side" and self._active_side_mode()!="overview":
                self._remember_side_camera(self._bound[k],w,h)
            self._schedule_camera(k)

    def _open_detail_at(self,s,span):
        self._drag=self._pan=None
        a,b=_interval(s-span/2,s+span/2,self.cloud.s_range)
        if self.current_interval!=(a,b) and not self.set_interval(a,b):
            return
        self.set_side_mode("section")

    def _double_click(self,k,e):
        if self._picking_band or self.editor.mode!="browse":
            return self._pointer(k,"start",e)
        if k=="side" and self._active_side_mode()=="overview" and self._bound[k] and self.current_interval:
            s,_=self._world(k,e.x,e.y)
            self._open_detail_at(s,self.current_interval[1]-self.current_interval[0])
        else:
            self._reset(k)
        return "break"

    def _zoom(self,k,e):
        b,base=self._bound[k],self._base[k]
        if not b or not base or not e.delta or self._picking_band:
            return
        x,y=self._world(k,e.x,e.y); factor=.75 if e.delta>0 else 1/.75
        self._zoom_at(k,factor,x,y)

    def _zoom_at(self,k,factor,x,y):
        b,base=self._bound[k],self._base[k]
        if not b or not base or not math.isfinite(factor) or factor<=0:
            return
        getattr(self,"_fit_on_resize",set()).discard(k)
        xspan=(b[1]-b[0])*factor
        if k=="side" and self._active_side_mode()=="overview" and factor<1 and xspan<=MAX_SPAN:
            # Enter the very interval that would have been visible after
            # zooming. This promotes the overview sample to full-density data.
            centre=x+((b[0]+b[1])/2-x)*factor
            self._open_detail_at(centre,xspan)
            return
        metric=k=="side" and self._active_side_mode()!="overview"
        if metric:
            # A new interval can fit at a very different scale. Never snap the
            # camera to that fit during an ordinary wheel or button gesture.
            if (factor<1 and xspan<(base[1]-base[0])/1000 or
                    factor>1 and xspan>(base[1]-base[0])*1000):
                return
        else:
            if xspan<(base[1]-base[0])/1000:
                return
            if xspan>=base[1]-base[0]:
                self._reset(k); return
        self._bound[k]=(x+(b[0]-x)*factor,x+(b[1]-x)*factor,
                        y+(b[2]-y)*factor,y+(b[3]-y)*factor)
        if metric:
            self._remember_side_camera(self._bound[k],*_pixels(self._canvas[k]))
        self._schedule_camera(k)

    def _reset(self,k):
        getattr(self,"_fit_on_resize",set()).discard(k)
        if k=="side":
            self._side_camera=None
        self._bound[k]=None
        self._schedule(k,0)

    def reset_cross(self):
        self._reset("cross")

    def reset_side(self):
        self.set_side_mode("overview")

    def close(self):
        if self._closed: return
        if getattr(self,"editor",None) is not None and not self.editor.allow_close(): return
        self._closed=True
        if hasattr(self,"augmentation"):
            self.augmentation.shutdown()
        self._cancel_warm()
        if hasattr(self,"desk"):
            self.desk.close()
        if hasattr(self,"workflow"):
            if hasattr(self,"auto"):
                self.auto.reset()
            self.workflow.reset()
            self.tracking.close()
        scene = getattr(self,"scene3d",None)
        if scene is not None:
            scene.shutdown()
        self._cancel_sam()
        self._close_sam_channels()
        exporter = getattr(getattr(self,"editor",None),"exporter",None)
        if exporter is not None:
            exporter.shutdown()
        self._cancel_open.set()
        # Tk deletes Python command names on destroy, but Tcl after events can
        # live long enough to run in the next root's event loop.
        timers=list(self._after.values())+list(getattr(self,"_motion",{}).values())
        self._after.clear()
        if self._poll_timer is not None:
            timers.append(self._poll_timer)
            self._poll_timer=None
        for timer in timers:
            try:
                self.root.after_cancel(timer)
            except tk.TclError:
                pass
        for worker in self._workers.values():
            worker.close()
        self.root.destroy()
        # Give an active import a chance to see cancellation and remove its staging cache.
        self._workers["open"].thread.join(timeout=1.5)
        # After the window is gone, let an interrupted snapshot complete its
        # atomic write and cleanup before Python terminates its daemon thread.
        # Already opened independent trial windows are not joined or killed.
        if "sam" in self._workers:
            self._workers["sam"].thread.join()


def main(argv=None):
    parser=argparse.ArgumentParser(description="十号线隧道点云辅助标注")
    parser.add_argument("source",type=Path,nargs="?")
    parser.add_argument("--project-root",type=Path,help="V5 标注与设置目录，默认为 V5/projects")
    parser.add_argument("--cache-root",type=Path,help="点云分段索引目录")
    parser.add_argument("--export-root",type=Path,help="CSV 结果所在目录，默认与 projects 同级的 exports")
    parser.add_argument("--low-memory",action="store_true",help="以低内存模式启动")
    practice=parser.add_mutually_exclusive_group()
    practice.add_argument("--demo", action="store_true", help="在独立练习工程预选 BLK360 邻管")
    practice.add_argument("--auto-demo", action="store_true", help="在独立练习工程对 BLK360 自动预标七类设施")
    args=parser.parse_args(argv)
    if args.demo or args.auto_demo:
        if any((args.source,args.project_root,args.cache_root,args.export_root)):
            parser.error("练习模式使用单独的默认路径，请勿同时指定数据文件或输出目录。")
        args.source=DEFAULT_SOURCE
        args.project_root=ROOT/("demo-auto" if args.auto_demo else "demo")/"projects"
        args.cache_root=ROOT/"projects"
    project=args.project_root if args.project_root is not None else ROOT/"projects"
    cache=args.cache_root if args.cache_root is not None else project
    for old in (ROOT.parent/"V1"/"projects",ROOT.parent/"V2"/"projects",ROOT.parent/"V3"/"projects",ROOT.parent/"V4"/"projects",ROOT.parent/"projects"):
        if any(p.resolve()==old.resolve() or old.resolve() in p.resolve().parents
               for p in (project, cache, args.export_root or project.resolve().parent/"exports")):
            parser.error("旧工程保持只读。请使用独立的 V5 目录。")
    root=tk.Tk()
    Viewer(root,args.source if args.source is not None else _last_source(project),project,
           cache_root=cache,export_root=args.export_root,performance="低内存" if args.low_memory else None,demo="auto" if args.auto_demo else args.demo)
    root.mainloop()


if __name__=="__main__":
    main()
