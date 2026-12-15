"""Local Point-SAM on a viewer snapshot or the four prepared crops. No production label access."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
import uuid
from pathlib import Path

import numpy as np
from prepare_trials import LAB, paths
from src.sam_bridge import load_snapshot
from src.model_paths import lab_dependency, choose_device, verify_checkpoint

CASES={"BLK360 · 相邻管线":"blk_pilot","BLK360 · 后续区段":"blk_forward",
       "RTC360 · 壁带":"rtc_wall","BLK360 · 支架附近":"blk_support"}
MODES={"统一灰色":"constant","第四列灰度":"scalar"}
WEIGHTS=lab_dependency(LAB,"weights/model.safetensors")
CUSTOM_LABEL="主程序选定的区段和壁带"
WALL_NAMES={"section":"全断面","left":"左壁","right":"右壁","custom":"自定义壁带","example":"邻管示例"}
MEMORY_HINT="显存或内存不足。请在主程序缩短区段或缩小壁带，再重新打开智能点选。"


class TrialStartupError(RuntimeError):
    """The Tk window could not accept its initial snapshot."""


def memory_failure(error):
    return isinstance(error,MemoryError) or any(s in str(error).lower() for s in (
        "out of memory","cannot allocate","unable to allocate","not enough memory","memoryerror",
        "not enough free memory","failed to allocate","not enough space for image buffer"))


def snapshot_case_id(meta):
    return "view_"+meta["snapshot_id"]


def snapshot_caption(meta):
    lo,hi=meta["s_range"]
    label=WALL_NAMES[meta["wall_mode"]]
    box=meta["wall_bounds"]
    if box is not None:
        def pair(i):
            left="不限" if box[i] is None else f"{box[i]:.4f}"
            right="不限" if box[i+1] is None else f"{box[i+1]:.4f}"
            return f"{left} 至 {right}"
        label+=f"（u {pair(0)}，h {pair(2)}）"
    return (f"{meta['source_name']}  ·  沿程 s {lo:.4f} 至 {hi:.4f}  ·  {label}  ·  "
            f"{meta['point_count']:,} 个原始点\n固定快照 {meta['snapshot_id'][:12]}。主程序切段不会更改本窗口。")


def features(raw,mode):
    if mode=="constant":gray=np.full(len(raw),128/255,dtype=np.float32)
    else:
        a,b=np.quantile(raw,[.01,.99])
        gray=np.clip((raw.astype(np.float32)-a)/max(b-a,1.),0.,1.).astype(np.float32)
    return np.repeat(gray[:,None],3,axis=1)


def hit(xy,x,y,rows=None):
    """Pick visible points within 8 px, in stable distance order; retain ties for disambiguation."""
    if rows is None:
        xs=xy[:,0];cand=np.flatnonzero((xs>=x-8)&(xs<=x+8))
    else:
        rows=np.asarray(rows,dtype=np.intp);xs=xy[rows,0];cand=rows[(xs>=x-8)&(xs<=x+8)]
    dx,dy=xy[cand,0]-x,xy[cand,1]-y
    dist=dx*dx+dy*dy
    take=np.flatnonzero(dist<=64)
    return cand[take[np.argsort(dist[take],kind="stable")]]


def project_raster(p,co,sc,w,h):
    """Build full-precision pick positions and an immutable background for this view."""
    xy=(p-co)*[1/sc,-1/sc]+[(w-1)/2,(h-1)/2]
    # Clipping is only for raster indexing. Never discard an original point from the picker.
    px=np.clip(np.rint(xy[:,0]),-1,w).astype(np.int32)
    py=np.clip(np.rint(xy[:,1]),-1,h).astype(np.int32)
    visible=(px>=0)&(px<w)&(py>=0)&(py<h)
    linear=py*w+px;linear[~visible]=-1
    base=np.empty((h,w,3),np.uint8);base[:]=[16,31,40]
    base.reshape(-1,3)[linear[visible]]=[174,205,212]
    return xy,linear,base


def paint_overlay(image,linear,rows,color):
    ids=linear[rows]
    image.reshape(-1,3)[ids[ids>=0]]=color


def save_result(root,case,mode,source,ids,meta=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    out=root/(case+"_"+time.strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:10]+".csv")
    # Single locally published file; no partial candidate CSV on write failure.
    tmp=out.with_suffix(".tmp")
    side=out.with_suffix(".json");sidetmp=out.with_suffix(".json.tmp");side_published=False
    try:
        with tmp.open("x",encoding="utf-8-sig",newline="") as f:
            writer=csv.writer(f);writer.writerow(["point_id","source_sha256","trial_case","features","status"])
            writer.writerows((int(i),source,case,mode,"model_candidate") for i in ids)
        if meta is not None:
            with sidetmp.open("x",encoding="utf-8") as f:json.dump(meta,f,ensure_ascii=False,indent=2)
            sidetmp.rename(side);side_published=True
        tmp.rename(out)
    except Exception:
        if side_published:side.unlink(missing_ok=True)
        raise
    finally:
        tmp.unlink(missing_ok=True);sidetmp.unlink(missing_ok=True)
    return out


class Engine:
    """Only this worker owns the model; keep one replacement request and ignore stale results."""
    def __init__(self,device,factory=None):
        self.device,self.factory=device,factory
        self.runtime = {}
        self.results=queue.SimpleQueue();self.cv=threading.Condition()
        self.job=None;self.seq=0;self.closed=False
        self.thread=threading.Thread(target=self._loop,name="point-sam-inference",daemon=False)
        self.thread.start()
    def request(self,key,data,clicks):
        with self.cv:
            self.seq+=1;self.job=(self.seq,key,data,tuple(clicks));self.cv.notify()
            return self.seq
    def stop(self):
        with self.cv:
            self.closed=True;self.seq+=1;self.job=None;self.cv.notify()
    def _loop(self):
        model=None;active=None;previous=();history=[]
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.job is not None or self.closed)
                if self.closed:return
                seq,key,d,clicks=self.job;self.job=None
            try:
                if model is None:
                    if self.factory is None:
                        if not WEIGHTS.is_file():raise FileNotFoundError("尚未找到完整模型权重 "+str(WEIGHTS))
                        import torch
                        self.device = choose_device(torch.cuda, self.device)
                        digest = verify_checkpoint(WEIGHTS)
                        from adapter.point_sam_runtime import PointSAMRuntime
                        model=PointSAMRuntime(WEIGHTS,device=self.device)
                        self.runtime = dict(model="Point-SAM ViT-L", device=self.device,
                            checkpoint_sha256=digest, torch=str(torch.__version__),
                            groups=model.num_groups, group_size=model.group_size)
                    else:model=self.factory()
                if seq!=self.seq:continue
                if key!=active:
                    active=None;previous=();history=[]
                    model.encode(np.column_stack([d[k] for k in "xyz"]),features(d["source_value"],key[1]))
                    active=key
                n=0
                while n<min(len(clicks),len(previous)) and clicks[n]==previous[n]:n+=1
                history=history[:n];previous=previous[:n]
                for i in range(n,len(clicks)):
                    if seq!=self.seq:break
                    rows,labels=zip(*clicks[:i+1])
                    ans=model.predict(rows,labels,prev_logits=history[-1] if history else None)
                    history.append(ans["logits"]);previous=clicks[:i+1]
                if seq==self.seq:
                    mask=None if not clicks else np.array(history[-1]>0)
                    self.results.put((seq,"ok",mask))
            except Exception as err:
                active=None;previous=();history=[]
                self.results.put((seq,"oom" if memory_failure(err) else "error",str(err) or repr(err)))


def _id_digest(ids):
    return hashlib.sha256(np.ascontiguousarray(ids, dtype="<u4")).hexdigest()


def _save_trace(directory, metadata, point_ids, selected):
    """Persist the exact point order and selection captured at return-button time."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (uuid.uuid4().hex + ".npz")
    temp = path.with_suffix(".tmp")
    metadata = dict(metadata, order_sha256=_id_digest(point_ids),
                    selected_sha256=_id_digest(selected), candidate_points=len(selected))
    try:
        with temp.open("xb") as stream:
            np.savez_compressed(stream, point_id=point_ids, selected_ids=selected,
                                meta_json=np.array(json.dumps(metadata, ensure_ascii=False, allow_nan=False)))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def _receipt(trace, request_id, status):
    if trace is None:
        return ""
    temp = trace.with_suffix(".tmp")
    try:
        payload = dict(request_id=request_id, status=status, time_unix=time.time())
        temp.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
        os.replace(temp, trace.with_suffix(".json"))
        return ""
    except OSError:
        return " 本地回执写入失败，请核对传回记录。"


def publish_and_wait(folder,meta,point_ids,mask,revision,events,stop,transport=None,audit=None):
    """Publish the exact displayed result at click time. No worker touches Tk."""
    trace=request_id=None
    try:
        if transport is None:
            from src import sam_return as transport
        selected=point_ids[mask]
        if audit is not None:
            trace = _save_trace(audit[0], audit[1], point_ids, selected)
        request_id=transport.send_candidate(folder,meta,selected)
        _receipt(trace, request_id, "sent")
        events.put((revision,"waiting",""))
        # A conflict dialog in the host may wait for its user. Do not time out
        # and accidentally submit a second packet while it is still pending.
        while not stop.is_set():
            ack=transport.read_ack(folder,request_id)
            if ack is not None:
                status=ack["status"]
                if status not in ("accepted","rejected"):
                    raise ValueError("主程序回复了无法识别的回执。")
                warning = _receipt(trace, request_id, status)
                events.put((revision,status,str(ack["message"]) + warning))
                return
            stop.wait(.18)
        _receipt(trace, request_id, "unconfirmed")
    except Exception as err:
        closed=transport is not None and isinstance(err,getattr(transport,"ReturnClosed",()))
        status = "closed" if closed else "error"
        _receipt(trace, request_id, status)
        events.put((revision,status,str(err) or type(err).__name__))


class Trial:
    def __init__(self,root,device="auto",factory=None,output=None,session_kind="interactive",
                 input_path=None,return_dir=None):
        self.opened_at=time.perf_counter()
        self.root=root;self.output=Path(output) if output else LAB/"user_trials"
        self.engine=None;self._engine_args=(device,factory)
        self.input_path=None if input_path is None else Path(input_path)
        if return_dir is not None and self.input_path is None:
            raise TrialStartupError("从主程序传回候选需要该窗口的原始区段快照。")
        self.return_dir=None if return_dir is None else Path(return_dir)
        self._return_stop=threading.Event();self._return_events=queue.SimpleQueue()
        self._return_pending=None;self._return_closed=False;self._return_version=0
        self._return_painted=None;self._return_accepted=None;self._candidate_count=0
        self.return_status=tk.StringVar(value=("传回后可在主程序加点、减点并确认类别。"
            if self.return_dir is not None else "此窗口仅可另存候选。需要回传时，请在主程序点击“智能点选本段”。"))
        self.snapshot=None
        self.session_kind=session_kind;self._pending_event=None
        self.case=tk.StringVar(value=CUSTOM_LABEL if self.input_path else next(iter(CASES)))
        self.mode=tk.StringVar(value=next(iter(MODES)));self.source_text=tk.StringVar()
        self.sign=tk.IntVar(value=1);self.status=tk.StringVar();self.inspect=tk.StringVar()
        self.cv={};self.img={};self.xy={};self.bounds={};self.raster={}
        self.first=None;self.pool=[];self.order=[];self.pos=0;self.clicks=[];self.mask=None;self.seq=0
        self._closed=False;self._draw_timer=None;self._poll_timer=None
        root.title("Point-SAM · 十号线智能点选 V5");root.geometry("1120x720");root.minsize(850,540)
        root.protocol("WM_DELETE_WINDOW",self.close)
        tk.Label(root,text="十号线  /  Point-SAM 点选试验",bg="#193647",fg="white",anchor="w",padx=16,pady=10,
                 font=("Microsoft YaHei UI",15,"bold")).pack(fill="x")
        opts=ttk.Frame(root,padding=(10,5));opts.pack(fill="x")
        for var,values in ((self.case,[CUSTOM_LABEL] if self.input_path else CASES),(self.mode,MODES)):
            cb=ttk.Combobox(opts,textvariable=var,values=list(values),state="readonly",width=22 if var is self.case else 12)
            cb.pack(side="left",padx=3);cb.bind("<<ComboboxSelected>>",lambda e:self.load())
            if self.input_path and var is self.case:cb.state(["disabled"])
        for msg,val in (("正点（目标）",1),("负点（排除）",0)):
            ttk.Radiobutton(opts,text=msg,variable=self.sign,value=val).pack(side="left",padx=5)
        ttk.Button(opts,text="撤回上个提示",command=self.undo).pack(side="left",padx=2)
        ttk.Button(opts,text="清空提示",command=self.clear).pack(side="left",padx=2)
        strip=ttk.Frame(root,padding=(10,3));strip.pack(fill="x")
        self.confirm_btn=ttk.Button(strip,text="确认这个原点",command=self.confirm);self.confirm_btn.pack(side="left")
        ttk.Button(strip,text="上一候选点",command=lambda:self.cycle(-1)).pack(side="left",padx=2)
        ttk.Button(strip,text="下一候选点",command=lambda:self.cycle(1)).pack(side="left",padx=2)
        ttk.Button(strip,text="适配双图",command=self.fit).pack(side="left",padx=4)
        self.return_btn=ttk.Button(strip,text="传回主程序",command=self.return_candidate)
        self.return_btn.pack(side="right",padx=(5,0));self.return_btn.state(["disabled"])
        self.save_btn=ttk.Button(strip,text="保存候选点号 CSV",command=self.save);self.save_btn.pack(side="right")
        self.save_btn.state(["disabled"])
        ttk.Label(root,textvariable=self.source_text,wraplength=1000).pack(anchor="w",padx=14,pady=2)
        ttk.Label(root,text="先点一幅图，在另一幅图点击可缩小选择深度。核对原点号后确认，滚轮等比缩放。黄色为模型候选，本窗口不会写正式标签。",wraplength=810).pack(anchor="w",padx=14,pady=2)
        ttk.Label(root,textvariable=self.inspect).pack(anchor="w",padx=14,pady=3)
        ttk.Label(root,textvariable=self.return_status,wraplength=970).pack(anchor="w",padx=14,pady=(0,3))
        panels=ttk.Frame(root,padding=6);panels.pack(fill="both",expand=True);panels.rowconfigure(0,weight=1)
        for i,k in enumerate(("side","cross")):
            panels.columnconfigure(i,weight=1,uniform="view")
            frame=ttk.Frame(panels);frame.grid(row=0,column=i,sticky="nsew",padx=3)
            ttk.Label(frame,text=("侧视 · 沿程 s / 高度 h" if k=="side" else "横断面 · 横距 u / 高度 h")).pack(anchor="w")
            cv=tk.Canvas(frame,bg="#111f29",highlightthickness=0,width=100,height=100);cv.pack(fill="both",expand=True)
            self.cv[k]=cv
            cv.bind("<Configure>",lambda e,which=k:self.resized(which))
            cv.bind("<Button-1>",lambda e,which=k:self.pick(which,e.x,e.y))
            cv.bind("<MouseWheel>",lambda e,which=k:self.zoom(which,e))
        ttk.Label(root,textvariable=self.status,wraplength=820).pack(anchor="w",padx=12,pady=7)
        self._start()
    def _start(self):
        # UI construction and snapshot parsing do not start a non-daemon worker.
        # If a later initialization step fails after encode was queued, stop it too.
        try:
            if not self.load() and self.input_path:raise TrialStartupError(self.status.get())
            self.poll()
        except BaseException:
            if self.engine is not None:self.engine.stop()
            raise
    def _drop_scene(self,reason):
        # Invalidate pending inference AND after-idle paint acknowledgements.
        # Keep just the input path so another intentional load can retry.
        self.seq+=1;self.mask=None;self.display_seq=None;self._pending_event=None;self.clicks=[]
        self._invalidate_return()
        self.save_btn.state(["disabled"])
        if self.engine is not None:
            self.engine.stop();self.engine=None
        self.snapshot=None
        for name in ("d","key"):
            if hasattr(self,name):delattr(self,name)
        self.pts={};self.xy.clear();self.bounds.clear();self.raster.clear()
        for cv in self.cv.values():cv.delete("all")
        self.img.clear();self.forget()
        if self.input_path:self.source_text.set("未载入主程序快照  ·  "+str(self.input_path))
        else:self.source_text.set("未载入试验样本  ·  "+self.case.get())
        self.status.set(reason)
    def load(self):
        try:
            self._load_scene()
        except (MemoryError,OSError,ValueError,KeyError,tk.TclError) as exc:
            if isinstance(exc,tk.TclError) and not memory_failure(exc):raise
            reason="此样本未载入。"+(MEMORY_HINT if memory_failure(exc) else str(exc))
        else:return True
        self._drop_scene(reason)
        return False
    def _load_scene(self):
        if self.input_path:
            if self.snapshot is None:self.snapshot=load_snapshot(self.input_path)
            d,meta=self.snapshot
            key=(snapshot_case_id(meta),MODES[self.mode.get()])
            self.source_text.set(snapshot_caption(meta))
        else:
            key=(CASES[self.case.get()],MODES[self.mode.get()])
            with np.load(paths()[key[0]],allow_pickle=False) as f:d={k:f[k] for k in f.files}
            self.source_text.set("预设试验样本  ·  "+self.case.get())
        pts={axis:np.column_stack((d["s" if axis=="side" else "u"],d["h"])) for axis in self.cv}
        if not len(d["point_id"]):raise ValueError("输入为空")
        self.d=d;self.key=key;self.pts=pts;self.xy.clear()
        self.started=None;self.undo_count=0;self.events=[];self._pending_event=None;self.display_seq=None
        self.clicks=[];self.mask=None;self.forget();self.fit();self.request()
    def forget(self):
        self.first=None;self.pool=[];self.order=[];self.pos=0
        self.confirm_btn.state(["disabled"]);self.inspect.set("尚未选点")
    def fit(self):
        self.bounds.clear();self.raster.clear();self.schedule_draw()
    def schedule_draw(self):
        if self._draw_timer is None and not self._closed:self._draw_timer=self.root.after_idle(self.draw)
    def resized(self,k):
        self.xy.pop(k,None);self.raster.pop(k,None)
        self.schedule_draw()
    def draw(self):
        self._draw_timer=None
        try:self._draw_views()
        except (MemoryError,tk.TclError) as exc:
            if not memory_failure(exc):raise
        else:return
        self._drop_scene("双图未能绘制。"+MEMORY_HINT)
    def _draw_views(self):
        for k,cv in self.cv.items():
            cv.delete("all")
            w=max(2,cv.winfo_width());h=max(2,cv.winfo_height())
            if k not in self.pts:continue
            p=self.pts[k]
            if k not in self.bounds and min(w,h)>20:
                low=p.min(0);high=p.max(0)
                self.bounds[k]=((low+high)/2,max(np.max((high-low)/np.maximum([w-24,h-24],1))*1.05,1.e-9))
            if k not in self.bounds:continue
            co,sc=self.bounds[k]
            signature=(id(p),w,h,co[0],co[1],sc)
            if k not in self.raster or self.raster[k][0]!=signature:
                # Drop the old full-resolution arrays before rebuilding a large view.
                self.xy.pop(k,None);self.raster.pop(k,None)
                xy,linear,base=project_raster(p,co,sc,w,h)
                self.xy[k]=xy;self.raster[k]=(signature,linear,base)
            else:
                xy=self.xy[k];_,linear,base=self.raster[k]
            im=base.copy() if self.mask is not None or len(self.pool) else base
            if self.mask is not None:paint_overlay(im,linear,self.mask,[255,201,37])
            if len(self.pool):
                paint_overlay(im,linear,np.asarray(self.pool),[229,115,226])
            self.img[k]=tk.PhotoImage(master=cv,data=f"P6\n{w} {h}\n255\n".encode()+im.tobytes(),format="PPM")
            cv.create_image(0,0,anchor="nw",image=self.img[k])
            for row,sgn in self.clicks:
                x,y=xy[row];cv.create_oval(x-5,y-5,x+5,y+5,outline="#65fa98" if sgn else "#ff645e",width=2)
            if len(self.order):
                x,y=xy[self.order[self.pos]];cv.create_oval(x-7,y-7,x+7,y+7,outline="white",width=2)
            cv.create_text(8,h-8,text=f"横纵等比 · 100 像素 = {sc*100:.3g} 源单位",fill="#bdcfda",anchor="sw")
        if self.mask is not None and self.display_seq==self.seq and len(self.xy)==2:
            # Both canvases have queued their native redisplay idle handlers above.
            # Queue our timestamp after them; do not count just assigning the image as paint.
            self.root.after_idle(self.painted,self.seq)
    def painted(self,seq):
        if self._closed or seq!=self.seq or seq!=self.display_seq or self.mask is None:return
        if self._pending_event is not None:
            ev,begin=self._pending_event
            ev.update(status="painted",submit_to_both_canvases_ms=round((time.perf_counter()-begin)*1000,2))
            self._pending_event=None
        self.save_btn.state(["!disabled"])
        self._return_painted=self._return_version;self._sync_return()
    def zoom(self,k,e):
        if k not in self.bounds:return
        cv=self.cv[k];c,sc=self.bounds[k];factor=.8 if e.delta>0 else 1.25
        if not 1.e-7<sc*factor<1.e3:return
        ofs=np.array([e.x-(cv.winfo_width()-1)/2,(cv.winfo_height()-1)/2-e.y])
        self.bounds[k]=(c+ofs*sc*(1-factor),sc*factor);self.draw()
    def pick(self,k,x,y):
        if k not in self.xy:return
        consistent=self.first is not None and self.first!=k
        try:rows=hit(self.xy[k],x,y,self.pool if consistent else None)
        except MemoryError:
            self._drop_scene("拾点未完成。"+MEMORY_HINT);return
        if not len(rows):
            self.order=[];self.pos=0;self.confirm_btn.state(["disabled"]);self.schedule_draw()
            self.inspect.set("附近未命中，不能提交这个空位置。可放大后重选，或在最初那幅图更换目标。");return
        if not consistent:self.first=k;self.pool=rows
        self.order=rows;self.pos=0;self.show_pick()
    def show_pick(self):
        if not len(self.order):return
        i=self.order[self.pos];d=self.d
        self.inspect.set(f"待确认原点 {int(d['point_id'][i])}   s {d['s'][i]:.3f}   u {d['u'][i]:.3f}   h {d['h'][i]:.3f}   ·   点击附近第 {self.pos+1}/{len(self.order)} 个点")
        self.confirm_btn.state(["!disabled"]);self.draw()
    def cycle(self,delta):
        if len(self.order):
            self.pos=(self.pos+delta)%len(self.order);self.show_pick()
    def confirm(self):
        if not len(self.order):return
        if not self.clicks and not self.sign.get():
            self.inspect.set("第一个提示请选择目标正点。");return
        row=int(self.order[self.pos])
        if any(i==row for i,_ in self.clicks):
            self.inspect.set("这个原始点已有提示，选择别处或撤回旧提示。");return
        sign=self.sign.get()
        self.clicks.append((row,sign));self.forget();self.request("positive" if sign else "negative",row)
    def undo(self):
        if self.clicks:
            row,sign=self.clicks.pop();self.undo_count+=1
            self.forget();self.request("undo",row)
        else:self.forget();self.schedule_draw()
    def clear(self):
        self.clicks=[];self.forget();self.request("clear")
    def request(self,action=None,row=None):
        if not hasattr(self,"d"):return
        now=time.perf_counter()
        if self._pending_event is not None:self._pending_event[0]["status"]="superseded"
        self._pending_event=None
        if self.started is None and action in ("positive","negative"):self.started=now
        if action is not None and self.started is not None:
            ev={"action":action,"status":"submitted","point_id":int(self.d["point_id"][row]) if row is not None else None,
                "offset_s":round(now-self.started,4),"submit_to_both_canvases_ms":None}
            self.events.append(ev);self._pending_event=(ev,now)
        self.mask=None;self.save_btn.state(["disabled"]);self.schedule_draw()
        self._invalidate_return()
        self.status.set(f"后台正在处理 {len(self.d['s']):,} 个原始点，当前 {len(self.clicks)} 个提示。")
        if self.engine is None:self.engine=Engine(*self._engine_args)
        self.seq=self.engine.request(self.key,self.d,self.clicks)
    def poll(self):
        if self._closed:return
        self._poll_return()
        while self.engine is not None:
            try:seq,state,val=self.engine.results.get_nowait()
            except queue.Empty:break
            if seq!=self.seq:continue
            if state=="oom":
                self._drop_scene("推理未完成。"+MEMORY_HINT);break
            if state=="error":
                if self._pending_event is not None:self._pending_event[0]["status"]="error";self._pending_event=None
                self.status.set("推理未完成，可在主程序继续手工标注。"+str(val));continue
            self.mask=val
            self.display_seq=seq
            if val is None and self._pending_event is not None:
                self._pending_event[0]["status"]="no_mask";self._pending_event=None
            n=int(np.count_nonzero(val)) if val is not None else 0
            self._candidate_count=n
            self.status.set(f"样本 {len(self.d['s']):,} 点   ·   提示 {len(self.clicks)} 个   ·   黄色候选 {n:,} 点" if self.clicks else f"点云编码已就绪（{self.engine.device}）。请从目标正点开始。")
            self.schedule_draw()
        self._poll_timer=self.root.after(35,self.poll)
    def _invalidate_return(self):
        if (self.return_dir is not None and self._return_pending is None and not self._return_closed
                and self._return_accepted==self._return_version):
            self.return_status.set("提示或输入已更改。新候选需重新点击传回，主程序中的选区不会随之改变。")
        self._return_version+=1
        self._return_painted=None;self._candidate_count=0
        self._sync_return()
    def _can_return(self):
        return (self.return_dir is not None and self.snapshot is not None and not self._closed
                and not self._return_closed and self._return_pending is None
                and self.mask is not None and self.display_seq==self.seq and self._candidate_count>0
                and self._return_painted==self._return_version)
    def _sync_return(self):
        busy=self._return_pending is not None
        self.return_btn.configure(text="等待回传" if busy else
            "再次传回" if self._return_accepted==self._return_version else "传回主程序")
        self.return_btn.state(["!disabled" if self._can_return() else "disabled"])
    def return_candidate(self):
        if not self._can_return():return False
        version=self._return_version
        self._return_pending=version;self._sync_return()
        self.return_status.set(f"正在传回点击时选中的 {self._candidate_count:,} 个原始点。")
        # The engine replaces its result array on each prediction. Capture
        # object references here, then do the potentially large gather off Tk.
        now = time.perf_counter()
        record = dict(version=1, snapshot=self.snapshot[1], feature_mode=self.key[1],
            snapshot_file=str(self.input_path.resolve()), time_unix=time.time(),
            runtime=dict(self.engine.runtime), window_to_return_s=round(now-self.opened_at,4),
            first_prompt_to_return_s=None if self.started is None else round(now-self.started,4),
            prompts=[dict(point_id=int(self.d["point_id"][row]), positive=bool(s)) for row,s in self.clicks],
            events=[dict(e) for e in self.events], undo_count=self.undo_count)
        audit = (self.output / "returns", record)
        worker=threading.Thread(target=publish_and_wait,args=(self.return_dir,self.snapshot[1],
            self.d["point_id"],self.mask,version,self._return_events,self._return_stop),
            kwargs={"audit":audit},
            name="point-sam-return",daemon=False)
        try:worker.start()
        except RuntimeError as err:
            self._return_pending=None;self.return_status.set("未能启动回传。"+str(err))
            self._sync_return()
            return False
        return True
    def _poll_return(self):
        while True:
            try:version,state,message=self._return_events.get_nowait()
            except queue.Empty:return
            if self._return_pending!=version:continue
            if state=="waiting":
                self.return_status.set("正在等主程序接收。若主窗口出现选区提示，请在主窗口选择。")
                continue
            self._return_pending=None
            if state=="accepted":
                self._return_accepted=version
                msg="已传回主程序。"+message
                if version!=self._return_version:msg+=" 本窗口的候选后来已变更，新的结果尚未传回。"
            elif state=="closed":
                self._return_closed=True
                msg="回传连接已关闭。仍可保存候选 CSV，或回到主程序重新打开智能点选。"
            elif state=="rejected":
                msg="主程序未接收此次候选。"+message
            else:
                msg="未能确认回传结果。请先到主程序核对选区。"+message
            self.return_status.set(msg);self._sync_return()
    def save(self):
        if self.mask is None:return
        metadata={"session_kind":self.session_kind,"case":self.key[0],"feature_mode":self.key[1],"candidate_points":int(self.mask.sum()),
            "source_sha256":str(self.d["source_sha256"]),"first_prompt_submit_to_export_click_s":None if self.started is None else round(time.perf_counter()-self.started,4),
            "undo_count":self.undo_count,"events":list(self.events),"prompts":[{"point_id":int(self.d["point_id"][i]),"positive":bool(s)} for i,s in self.clicks]}
        if self.snapshot is not None:
            metadata["snapshot"]=self.snapshot[1]
            metadata["snapshot_file"]=str(self.input_path.resolve())
        try:path=save_result(self.output,*self.key,str(self.d["source_sha256"]),self.d["point_id"][self.mask],metadata)
        except MemoryError:
            self._drop_scene("候选未保存。"+MEMORY_HINT);return
        except OSError as err:self.status.set("保存失败。"+str(err));return
        self.status.set("候选点号已另存到 "+str(path))
    def close(self):
        if self._closed:return
        self._closed=True
        self._return_stop.set()
        if self.engine is not None:self.engine.stop()
        for tok in (self._poll_timer,self._draw_timer):
            if tok:self.root.after_cancel(tok)
        self.root.destroy()

if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument("--device",default=os.environ.get("POINT_SAM_DEVICE","auto"))
    arg.add_argument("--input",type=Path,help="由标注主程序导出的区段和壁带 NPZ 快照")
    arg.add_argument("--return-dir",type=Path,help="由当前主程序提供的候选回传目录")
    # A manually reopened snapshot stays offline unless a live viewer supplies a channel.
    args=arg.parse_args()
    if args.return_dir is not None and args.input is None:arg.error("--return-dir 需要同时提供 --input")
    root=tk.Tk()
    try:
        app=Trial(root,args.device,input_path=args.input,return_dir=args.return_dir);root.mainloop()
    except (TrialStartupError,MemoryError,tk.TclError) as err:
        print("试验未启动 · "+(MEMORY_HINT if memory_failure(err) else str(err)),file=sys.stderr,flush=True)
        try:root.destroy()
        except tk.TclError:pass
        sys.exit(2)
