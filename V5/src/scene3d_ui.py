"""Synchronized read-only 3D companion for the two original annotation canvases."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import math
import threading
import tkinter as tk
from tkinter import ttk
from tkinter import font as tkfont

from .alignment import frame_at
from .annotations import FACILITY_IDS, LABEL_NAMES
from .scene3d import (BLOCK, LOW_BACKGROUND_LIMIT, LOW_MARKED_LIMIT, Camera, interaction_scene,
                      pixels_per_unit, prepare_scene, render_scene, view_basis)
from .selection import CLASS_COLORS, SELECTION_COLOR
from .side_detail import wall_mask


BG = "#0f1d27"
INK = "#182b40"
MUTED = "#586c81"
ACCENT = "#087f74"
PAGE = "#f2f5f9"
HEADER = "#14263a"
FONT = "Microsoft YaHei UI"
MODES = {"section":"本段全宽","left":"左壁带","right":"右壁带","custom":"自选壁带","example":"邻管示例"}
NAMES = {i: LABEL_NAMES[i] for i in FACILITY_IDS}
LAYERS = {0:"待确认", **NAMES}
PRESETS = (("斜视",28.,16.), ("沿增程",-90.,0.), ("侧视",0.,0.), ("俯视",0.,90.))


@dataclass(frozen=True, eq=False)
class _Snapshot:
    geometry: tuple
    key: tuple
    part: dict
    labels: object
    candidate: object
    alignment: dict
    interval: tuple
    mode: str
    region: tuple | None
    width: float | None
    marked: bool
    layer: int | None = None
    low_memory: bool = False


@dataclass(frozen=True, eq=False)
class _Job:
    serial: int
    snap: _Snapshot
    w: int
    h: int
    camera: Camera
    interactive: bool = False


def _prepare(snap, cancelled=None):
    """Run all mask evaluation and sampling in the renderer thread."""
    if snap.mode=="example":
        from .viewer import _side_wall_mask as mask_for
        keys=("x","y")
    else:
        def mask_for(part):
            return wall_mask(part,snap.mode,snap.region,snap.width)
        keys=("u","h")
    if snap.mode!="section" and len(snap.part["id"])>BLOCK:
        def mask(sl):
            return mask_for({k:snap.part[k][sl] for k in keys})
    else:
        mask=mask_for(snap.part)
    options={}
    if snap.layer is not None:options["layer"]=snap.layer
    if snap.low_memory:
        options.update(background_limit=LOW_BACKGROUND_LIMIT,marked_limit=LOW_MARKED_LIMIT)
    if cancelled is not None:options["cancelled"]=cancelled
    frame=frame_at(snap.alignment,.5*sum(snap.interval))
    return prepare_scene(snap.part,snap.labels,snap.candidate,mask,
                         marked_only=snap.marked,frame=frame,**options)


class _LatestFrame:
    """One bounded job and result slot. Tk objects stay on the UI thread."""
    def __init__(self, prepare=_prepare, render=render_scene):
        self.prepare=prepare
        self.render=render
        self.cv=threading.Condition()
        self.pending=self.result=self.desired=None
        self.closed=False
        self.dropped=False
        self.thread=threading.Thread(name="V5-3D-render",target=self._loop,daemon=True)
        self.thread.start()

    def submit(self,job):
        with self.cv:
            if self.closed:return
            # The same immutable object is reused across camera-only requests.
            # Strong identity also prevents Python id reuse across edits.
            if self.desired is not job.snap:
                self.result=None
            self.desired=job.snap
            self.pending=job
            self.cv.notify()

    def invalidate(self):
        with self.cv:
            self.pending=self.result=self.desired=None
            self.dropped=True
            self.cv.notify()

    def take(self):
        with self.cv:
            r,self.result=self.result,None
            return r

    def close(self):
        with self.cv:
            self.closed=True
            self.pending=self.result=self.desired=None
            self.cv.notify()

    def _loop(self):
        cached=scene=preview=None
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.closed or self.dropped or self.pending is not None)
                if self.closed:return
                if self.dropped:
                    self.dropped=False;cached=scene=preview=None
                job,self.pending=self.pending,None
            if job is None:continue
            error=ppm=draw=None
            try:
                if cached is not job.snap:
                    cached=scene=preview=None
                    if self.prepare is _prepare:
                        scene=self.prepare(job.snap,cancelled=lambda:self.closed or self.desired is not job.snap)
                    else:
                        scene=self.prepare(job.snap)
                    cached=job.snap
                with self.cv:
                    if self.closed:return
                    if self.desired is not job.snap:continue
                    # Motion during a long prepare uses the latest camera once it is ready.
                    if self.pending is not None and self.pending.snap is job.snap:
                        job,self.pending=self.pending,None
                if job.interactive:
                    if preview is None:
                        preview=interaction_scene(scene,getattr(job.snap,"low_memory",False))
                    draw=preview
                else:draw=scene
                ppm=self.render(draw,job.w,job.h,job.camera)
            except Exception as exc:
                error=("内存不足，可缩短段宽或框取较小壁带。" if isinstance(exc,MemoryError)
                       else str(exc) or type(exc).__name__)
            finally:
                # A Tk thread can navigate while NumPy releases the GIL.
                # Retain no old part/labels in the idle worker after delivery.
                with self.cv:
                    if not self.closed and self.desired is job.snap and (ppm is not None or error is not None):
                        self.result=(job,draw,ppm,error)
                job=ppm=draw=None


def _zoom_at(camera, factor, x, y):
    """Zoom about a screen-point offset from the viewport centre."""
    zoom=min(96.,max(.125,camera.zoom*factor))
    k=zoom/camera.zoom
    return replace(camera,zoom=zoom,pan_x=x+(camera.pan_x-x)*k,pan_y=y+(camera.pan_y-y)*k)


def _scale_step(scale, max_pixels):
    """Longest 1/2/5 × 10^n source-unit bar fitting the available screen width."""
    units=max_pixels/scale
    base=10.**math.floor(math.log10(units))
    length=next(k*base for k in (5.,2.,1.) if k*base<=units*(1.+1e-12))
    return length,length*scale


class Scene3DWindow:
    """Lazy local window. Call sync() on the Tk thread when immutable host data change."""
    def __init__(self,viewer):
        self.v=viewer
        self.root=viewer.root
        self.window=self.canvas=self.image=self.scene=None
        self.camera=Camera()
        self.rendered_version=-1
        self.requested_version=0
        self.last_error=None
        self._snap=self._worker=self._poll_id=self._size_id=self._gesture=None
        self._geometry=self._wait_state=None
        self._refine_id=None
        self._view_buttons={}
        self._tiles={}
        self._layer_columns=0
        self._view=None
        self.layer=None
        self.clear_button=None
        self._layer_source=None
        self._dead=False

    def open(self):
        if self._dead:return
        if self.window is not None:
            self.window.deiconify();self.window.lift();self.sync();return
        win=self.window=tk.Toplevel(self.root)
        win.title("三维联动视图  ·  V5")
        win.configure(bg=PAGE)
        win.minsize(515,460)
        sw,sh=self.root.winfo_screenwidth(),self.root.winfo_screenheight()
        width=max(515,min(790,sw//2-12))
        height=max(460,min(740,sh-105))
        right=self.root.winfo_rootx()+self.root.winfo_width()+8
        x=right if right+width<=sw else max(0,sw-width-12)
        y=max(0,min(self.root.winfo_rooty(),sh-height-60))
        win.geometry(f"{width}x{height}+{x}+{y}")
        win.protocol("WM_DELETE_WINDOW",self.close)
        win.bind("<Escape>",lambda e:self.close())
        win.bind("<KeyPress>",self._shortcut)
        self.camera=Camera()
        self.marked_only=tk.BooleanVar(master=win,value=False)
        self.show_neighborhood=tk.BooleanVar(master=win,value=False)
        self.scope=tk.StringVar(master=win,value="等待当前区段")
        self.status=tk.StringVar(master=win,value="")
        self.class_text={i:tk.StringVar(master=win,value="—") for i in NAMES}
        self.candidate_text=tk.StringVar(master=win,value="—")
        self._header(win)
        self._footer(win)
        self.canvas=tk.Canvas(win,bg=BG,highlightthickness=0,cursor="fleur",height=150,width=300)
        self.canvas.pack(fill="both",expand=True)
        self.canvas.bind("<Configure>",self._resized)
        self.canvas.bind("<ButtonPress-1>",lambda e:self._start(e,"rotate"))
        self.canvas.bind("<ButtonPress-3>",lambda e:self._start(e,"pan"))
        self.canvas.bind("<B1-Motion>",self._motion)
        self.canvas.bind("<B3-Motion>",self._motion)
        self.canvas.bind("<ButtonRelease-1>",self._stop)
        self.canvas.bind("<ButtonRelease-3>",self._stop)
        self.canvas.bind("<MouseWheel>",self._wheel)
        self.canvas.bind("<Button-4>",lambda e:self._wheel(e,1))
        self.canvas.bind("<Button-5>",lambda e:self._wheel(e,-1))
        self.canvas.bind("<Double-Button-1>",lambda e:self.reset_view())
        self._worker=_LatestFrame()
        self.sync(force=True)
        self._poll_id=self.root.after(18,self._poll)

    def _header(self,win):
        head=tk.Frame(win,bg=HEADER,padx=14,pady=8)
        head.pack(fill="x")
        cube=tk.Canvas(head,width=26,height=26,highlightthickness=0,bg=HEADER)
        cube.pack(side="left",padx=(0,9))
        cube.create_polygon(13,1,24,7,24,19,13,25,2,19,2,7,outline="#62dfce",fill="#1d4655",width=1.5)
        cube.create_line(2,7,13,13,24,7,fill="#62dfce",width=1.5)
        cube.create_line(13,13,13,25,fill="#62dfce",width=1.5)
        tk.Label(head,text="三维联动视图",font=(FONT,12,"bold"),fg="white",bg=HEADER).pack(side="left")
        tk.Label(head,text="只读  ·  跟随二维编辑",font=(FONT,9),fg="#a5d7d5",bg=HEADER).pack(side="right")
        tk.Label(win,textvariable=self.scope,bg="white",fg=MUTED,anchor="w",font=(FONT,9),
                 padx=12,pady=5).pack(fill="x")
        tools=tk.Frame(win,bg=PAGE,padx=10,pady=6)
        tools.pack(fill="x")
        tools.columnconfigure(1,weight=1)
        views=tk.Frame(tools,bg=PAGE)
        views.grid(row=0,column=0,sticky="w")
        for label,yaw,elevation in PRESETS:
            button=tk.Button(views,text=label,font=(FONT,9),padx=8,pady=4,
                             borderwidth=0,relief="flat",bg="white",fg=INK,
                             activebackground="#c5e9e4",activeforeground=INK,cursor="hand2",
                             command=lambda y=yaw,e=elevation:self.preset(y,e))
            button.pack(side="left",padx=(0,2))
            self._view_buttons[(yaw,elevation)]=button
        self._update_preset()
        options=tk.Frame(tools,bg=PAGE)
        options.grid(row=0,column=1,sticky="e")
        ttk.Checkbutton(options,text="全宽背景",variable=self.show_neighborhood,
                        command=self.toggle_background).pack(side="left",padx=(0,8))
        self.marked_button=ttk.Checkbutton(options,text="仅候选与分类",
                                          variable=self.marked_only,command=self.toggle_marked)
        self.marked_button.pack(side="left",padx=(0,8))
        ttk.Button(options,text="复位",width=5,command=self.reset_view).pack(side="left")

        def arrange(event):
            narrow=event.width<views.winfo_reqwidth()+options.winfo_reqwidth()+32
            options.grid_configure(row=int(narrow),column=int(not narrow),
                                   columnspan=2 if narrow else 1,
                                   sticky="w" if narrow else "e",pady=(4 if narrow else 0,0))
        tools.bind("<Configure>",arrange)

    def _footer(self,win):
        info=tk.Frame(win,bg=PAGE,padx=12,pady=5)
        info.pack(side="bottom",fill="x")
        tk.Label(info,textvariable=self.status,anchor="w",width=1,bg=PAGE,fg=MUTED,
                 font=(FONT,9)).pack(fill="x",expand=True)
        panel=tk.Frame(win,bg="white",padx=10,pady=7)
        panel.pack(side="bottom",fill="x")
        title=tk.Frame(panel,bg="white")
        title.pack(fill="x",pady=(0,4))
        tk.Label(title,text="图层",bg="white",fg=INK,font=(FONT,10,"bold")).pack(side="left")
        tk.Label(title,text="单击单独查看，再次单击恢复",bg="white",fg=MUTED,
                 font=(FONT,9)).pack(side="left",padx=(8,0))
        self.clear_button=tk.Button(title,text="显示全部  0",command=self.show_all,font=(FONT,9),
                                    bg="white",fg=ACCENT,bd=0,padx=5,pady=1,activeforeground=ACCENT,
                                    activebackground="#e2f4f1",cursor="hand2")
        self.clear_button.pack(side="right")
        legend=tk.Frame(panel,bg="white")
        legend.pack(fill="x")
        for key,label in LAYERS.items():
            var=self.candidate_text if key==0 else self.class_text[key]
            color=SELECTION_COLOR if key==0 else CLASS_COLORS[key]
            tile=tk.Frame(legend,bg=PAGE,highlightthickness=1,highlightbackground=PAGE,
                          highlightcolor=ACCENT,padx=6,pady=3,takefocus=True,cursor="hand2")
            chip=tk.Canvas(tile,width=11,height=11,highlightthickness=0,bg=PAGE)
            chip.create_oval(1,1,10,10,fill=color,outline="#698495")
            chip.pack(side="left")
            name=tk.Label(tile,text=label,font=(FONT,9),fg=INK,bg=PAGE)
            name.pack(side="left",padx=(4,0))
            count=tk.Label(tile,textvariable=var,font=("Segoe UI",9,"bold"),fg=MUTED,bg=PAGE)
            count.pack(side="right")
            self._tiles[key]=(tile,chip,name,count)
            for child in self._tiles[key]:
                child.bind("<Button-1>",lambda e,k=key:self.isolate(k))
            tile.bind("<Return>",lambda e,k=key:self.isolate(k))
            tile.bind("<space>",lambda e,k=key:self.isolate(k))
            tile.bind("<Enter>",lambda e,k=key:self._color_tile(k,True))
            tile.bind("<Leave>",lambda e,k=key:self._color_tile(k,False))

        preferred=tkfont.Font(root=win,font=(FONT,9)).measure("待确认  99,999,999")+36
        def arrange(width):
            columns=min(4,max(2,width//preferred))
            if columns==self._layer_columns:return
            self._layer_columns=columns
            for col in range(4):
                legend.columnconfigure(col,weight=int(col<columns),
                                       uniform="legend" if col<columns else "")
            for pos,(tile,*_) in enumerate(self._tiles.values()):
                row,col=divmod(pos,columns)
                tile.grid(row=row,column=col,sticky="ew",padx=2,pady=2)
        arrange(win.winfo_reqwidth())
        legend.bind("<Configure>",lambda event:arrange(event.width))
        self._update_layers()

    def _shortcut(self,event):
        if event.state & (0x4|0x8|0x20000):return
        key=event.keysym.lower()
        if key in ("1","2","3","4"):
            self.preset(*PRESETS[int(key)-1][1:])
        elif key=="0":self.show_all()
        elif key=="f":self.preset(self.camera.yaw,self.camera.elevation)
        elif key=="r":self.reset_view()
        else:return
        return "break"

    def _update_preset(self):
        angle=(self.camera.yaw,self.camera.elevation)
        active=angle if angle in self._view_buttons else None
        if self._view==active:return
        self._view=active
        for pair,button in self._view_buttons.items():
            button.configure(bg=ACCENT if pair==active else "white",
                             fg="white" if pair==active else INK)

    def _color_tile(self,key,hover=False):
        selected=key==self.layer
        bg="#d9f3ee" if selected else ("#e7f0f5" if hover else PAGE)
        frame,chip,name,count=self._tiles[key]
        for widget in (frame,chip,name,count):
            widget.configure(bg=bg)
        frame.configure(highlightbackground=ACCENT if selected else bg)
        name.configure(fg=ACCENT if selected else INK)
        count.configure(fg=ACCENT if selected else MUTED)

    def _update_layers(self):
        for key in self._tiles:self._color_tile(key)
        if self.clear_button is not None:
            filtered=self.layer is not None or self.marked_only.get()
            self.clear_button.configure(state="normal" if filtered else "disabled")

    def isolate(self,code):
        """Solo a candidate or committed class without changing the host selection."""
        if self.window is None:return
        if code is not None and code not in LAYERS:
            raise ValueError("未知的三维图层。")
        self.layer=None if self.layer==code else code
        self._gesture=None
        self.camera=Camera(yaw=self.camera.yaw,elevation=self.camera.elevation)
        self._update_layers()
        self.sync(force=True)
        return "break"

    def show_all(self):
        if self.window is None:return
        self.marked_only.set(False)
        return self.isolate(None)

    def _capture(self):
        v=self.v
        part=v.current_section;cloud=v.cloud
        if part is None or cloud is None or getattr(cloud,"is_preview",True) or v.current_interval is None:
            return None
        ed=v.editor;interval=tuple(v.current_interval)
        mode=v._active_side_mode()
        if mode=="overview" or (getattr(self,"show_neighborhood",None) is not None
                                and self.show_neighborhood.get()):mode="section"
        region=tuple(v.side_region) if mode=="custom" and v.side_region is not None else None
        width=v._wall_width() if mode in ("left","right") else None
        geom=(str(v.source),id(cloud),id(part),interval,mode,region,width)
        labels=cand=None
        if ed is not None and ed.part is part:
            labels=ed.labels
            cand=ed.candidate if ed.n else None
        marked=self.marked_only.get()
        low=bool(getattr(v,"low_memory",False))
        return _Snapshot(geom,(geom,id(labels),id(cand),marked,self.layer,low),part,labels,cand,
                         cloud.alignment,interval,mode,region,width,marked,self.layer,low)

    def _waiting_state(self):
        v=self.v
        name=Path(v.source).name
        interval=v.current_interval
        area=(f"{name}   ·   沿程 {interval[0]:.2f} 至 {interval[1]:.2f}"
              if interval is not None else name)
        error=getattr(v,"last_error",None)
        if error and v.cloud is None:
            return (area+"   ·   文件打开失败","未能打开点云",str(error),str(error))
        count=getattr(v,"count_var",None)
        if error and count is not None and count.get()=="区段读取失败":
            return (area+"   ·   区段读取失败","未能读取这一区段",str(error),str(error))
        return (area+"   ·   等待区段","等待全密度区段","在二维主窗口选择区段，读取完成后会自动显示。",None)

    def _show_waiting(self):
        scope,title,note,error=self._wait_state
        self.scope.set(scope)
        self._empty(title,note)
        self.last_error=error

    def sync(self,force=False):
        if self.window is None or self._dead:return
        if self._layer_source!=self.v.source:
            if self._layer_source is not None:
                self.layer=None
                self._update_layers()
            self._layer_source=self.v.source
        snap=self._capture()
        if snap is None:
            waiting=self._waiting_state()
            if force or self._snap is not None or self._wait_state!=waiting:
                self._cancel_refine()
                self._worker.invalidate()
                self.requested_version+=1
                self._geometry=self._snap=None
                self._wait_state=waiting
                self._show_waiting()
            return
        if not force and self._snap is not None and self._snap.key==snap.key:return
        if self._geometry!=snap.geometry:
            self.camera=Camera()
            self._gesture=None
        self._snap=snap;self._geometry=snap.geometry;self._wait_state=None
        self._empty("正在同步三维点云…","正在读取当前壁带的点和颜色。")
        a,b=snap.interval
        self.scope.set(f"{Path(self.v.source).name}   ·   沿程 {a:.2f} 至 {b:.2f}   ·   {MODES.get(snap.mode,snap.mode)}")
        self._request()

    def _empty(self,title,note):
        self.image=self.scene=None;self.rendered_version=-1;self.last_error=None
        self.canvas.delete("all")
        w=max(2,self.canvas.winfo_width());h=max(2,self.canvas.winfo_height())
        self.canvas.create_text(w/2,h/2,text=title,fill="#bedaeb",font=("Microsoft YaHei UI",13))
        self.status.set(note)
        for var in self.class_text.values():var.set("—")
        self.candidate_text.set("—")

    def _cancel_refine(self):
        if self._refine_id is not None:
            self.root.after_cancel(self._refine_id)
            self._refine_id=None

    def _refine(self):
        self._refine_id=None
        self._request()

    def _request(self,interactive=False):
        self._cancel_refine()
        self._update_preset()
        if self.window is None or self._snap is None:return
        w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
        if min(w,h)<12:return
        self.last_error=None
        self.requested_version+=1
        self._worker.submit(_Job(self.requested_version,self._snap,w,h,self.camera,interactive))
        if interactive:
            # Mouse wheels have no release event. Refine after a pause and
            # also recover if a drag finishes outside the client area.
            self._refine_id=self.root.after(140,self._refine)

    def _resized(self,e):
        # Coalesce a stream of native resize messages without retaining old buffers.
        if self.window is None:return
        if self._size_id is None:
            self._size_id=self.root.after(24,self._apply_size)

    def _apply_size(self):
        self._size_id=None
        if self._snap is None:
            if self.canvas is not None and self._wait_state is not None:self._show_waiting()
        else:self._request(interactive=self.scene is not None)

    def toggle_marked(self):
        self.layer=None
        if self.marked_only.get() and hasattr(self,"show_neighborhood"):
            self.show_neighborhood.set(False)
        self._update_layers()
        self.camera=Camera()
        self.sync(force=True)

    def toggle_background(self):
        self.layer=None
        if self.show_neighborhood.get():
            self.marked_only.set(False)
        self._update_layers()
        self.camera=Camera()
        self.sync(force=True)

    def reset_view(self):
        self._gesture=None;self.camera=Camera();self._request()
        return "break"

    def preset(self,yaw,elevation):
        self._gesture=None
        self.camera=replace(Camera(),yaw=yaw,elevation=elevation)
        self._request()

    def _start(self,e,kind):
        self._gesture=(kind,e.x,e.y,self.camera)
        return "break"

    def _stop(self,_):
        self._gesture=None
        if self._refine_id is not None:self._request()
        return "break"

    def _motion(self,e):
        if self._gesture is None or self._snap is None:return
        kind,x,y,initial=self._gesture
        dx=e.x-x;dy=e.y-y
        if kind=="rotate":
            self.camera=replace(initial,yaw=(initial.yaw-.42*dx+180)%360-180,
                                elevation=max(-90.,min(90.,initial.elevation+.38*dy)))
        else:self.camera=replace(initial,pan_x=initial.pan_x+dx,pan_y=initial.pan_y+dy)
        self._request(interactive=True)
        return "break"

    def _wheel(self,e,direction=None):
        if self.window is None or self._snap is None:return "break"
        ticks=direction if direction is not None else (math.copysign(min(4,max(1,abs(e.delta)/120)),e.delta) if e.delta else 0)
        self.camera=_zoom_at(self.camera,1.2**ticks,e.x-(self.canvas.winfo_width()-1)/2,e.y-(self.canvas.winfo_height()-1)/2)
        self._request(interactive=True)
        return "break"

    def _poll(self):
        self._poll_id=None
        if self.window is None or self._dead:return
        try:
            packet=self._worker.take()
            if packet is not None:self._paint(*packet)
        except (tk.TclError,MemoryError) as exc:
            if self.window is not None:
                self._empty("无法显示三维画面","请缩短段宽或重新打开三维视图。")
                self.last_error=str(exc) or type(exc).__name__
        finally:
            if self.window is not None and not self._dead:self._poll_id=self.root.after(18,self._poll)

    def _paint(self,job,scene,ppm,error):
        if (job.snap is not self._snap or job.serial<self.rendered_version or
            (job.w,job.h)!=(self.canvas.winfo_width(),self.canvas.winfo_height())):return
        if error is not None:
            self._empty("三维显示未完成",error);self.last_error=error
            return
        image=tk.PhotoImage(master=self.canvas,data=ppm,format="PPM")
        cv=self.canvas
        cv.delete("all");self.image=image;cv.create_image(0,0,image=image,anchor="nw")
        self.scene=scene;self.rendered_version=job.serial;self.last_error=None
        for i,var in self.class_text.items():var.set(f"{scene.class_counts[i]:,}")
        self.candidate_text.set(f"{scene.candidate_count:,}")
        quality="交互预览" if job.interactive else "等比正交投影"
        if job.snap.low_memory:quality+="  ·  低内存"
        self.status.set(f"范围 {scene.total_count:,} 点   ·   绘制 {scene.sample_count:,} 点   ·   {quality}")
        view="单独显示  /  "+LAYERS[job.snap.layer] if job.snap.layer is not None else (
            "候选与分类" if job.snap.marked else "全部图层")
        cv.create_text(14,12,text=view,anchor="nw",fill="#88ddd1",font=(FONT,9,"bold"),tags="info")
        cv.create_text(job.w-12,12,text=f"{job.camera.zoom:.2g}×    方位 {job.camera.yaw:.0f}°   仰角 {job.camera.elevation:.0f}°",
                       anchor="ne",fill="#cbdce3",font=(FONT,9),tags="info")
        if not scene.sample_count:
            if job.snap.layer is not None:
                text=f"本范围内没有{LAYERS[job.snap.layer]}点，按 0 显示全部"
            else:
                text="这里还没有待确认点或已分类点" if job.snap.marked and scene.total_count else "当前范围没有点"
            cv.create_text(job.w/2,job.h/2,text=text,fill="#cbdce3",font=("Microsoft YaHei UI",12))
        if job.h>=165:self._axes(cv,job)
        if scene.sample_count and job.w>=330 and job.h>=150:
            self._scale_bar(cv,job,scene)
        if job.w>=560 and job.h>=275:
            cv.create_text(job.w*.5,job.h-12,anchor="s",text="左拖旋转    右拖平移    滚轮缩放    双击复位",
                           fill="#9cb2bf",font=(FONT,9),tags="info")

    @staticmethod
    def _scale_bar(cv,job,scene):
        scale=pixels_per_unit(scene,job.w,job.h,job.camera)
        units,length=_scale_step(scale,min(130.,job.w*.23))
        right,y=job.w-16,job.h-15
        left=right-length
        cv.create_rectangle(right-max(108.,length)-8,y-31,right+8,y+8,
                            fill="#172c39",outline="#35505f",tags="scale")
        cv.create_text(right,y-9,text=f"{units:.4g} 源坐标单位",anchor="se",
                       fill="#dbeaf1",font=("Microsoft YaHei UI",9),tags="scale")
        cv.create_line(left,y-4,left,y,right,y,right,y-4,fill="#dbeaf1",width=2,tags="scale")

    @staticmethod
    def _axes(cv,job):
        right,up,_=view_basis(job.camera.yaw,job.camera.elevation)
        x0,y0=54,job.h-51
        cv.create_oval(x0-3,y0-3,x0+3,y0+3,fill="#a8c3d1",outline="",tags="axes")
        for i,(title,color) in enumerate((("沿程","#ffbd7a"),("左","#6cdbc8"),("上","#86bdff"))):
            dx=float(right[i])*25;dy=-float(up[i])*25
            if dx*dx+dy*dy<35:continue
            cv.create_line(x0,y0,x0+dx,y0+dy,fill=color,width=2,arrow="last",tags="axes")
            cv.create_text(x0+dx*1.48,y0+dy*1.48,text=title,fill=color,
                           font=("Microsoft YaHei UI",9),tags="axes")

    def close(self):
        if self.window is None:return
        for token in (self._poll_id,self._size_id,self._refine_id):
            if token is not None:
                try:self.root.after_cancel(token)
                except tk.TclError:pass
        self._poll_id=self._size_id=self._refine_id=None
        if self._worker is not None:self._worker.close()
        win=self.window
        self.window=self.canvas=self.image=self.scene=self._worker=self._snap=self._gesture=self._geometry=self._wait_state=None
        self.rendered_version=-1
        try:win.destroy()
        except tk.TclError:pass
        self.marked_button=self.marked_only=self.scope=self.status=self.candidate_text=None
        self.show_neighborhood=self.clear_button=None
        self._view=self.layer=self._layer_source=None
        self._layer_columns=0
        self._tiles.clear()
        self._view_buttons.clear()
        self.class_text={}

    def shutdown(self):
        self._dead=True
        self.close()
