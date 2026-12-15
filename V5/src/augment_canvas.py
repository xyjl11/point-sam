"""Linked, read-only views of source and augmented point-cloud samples."""
from __future__ import annotations

from dataclasses import replace
import math
import tkinter as tk
from tkinter import ttk

import numpy as np

from .annotations import FACILITY_IDS, LABEL_NAMES
from .scene3d import Camera, Scene, pixels_per_unit, render_scene, view_basis
from .scene3d_ui import _scale_step, _zoom_at
from .selection import CLASS_COLORS
from .ui_theme import EDGE, FOG, FONT, LIGHT, MINT, PANEL, TOOL


_BG = "#0f1d27"
_COLORS = {0: "#7b9faf", **CLASS_COLORS}
_VIEWS = {"断面": (90., 0.), "侧视": (0., 0.), "三维": (48., 18.)}
_HEADER = 30
_LEGEND = 30


def _sample(data):
    if data is None or not data:
        return None
    xyz = np.asarray(data["xyz"], dtype=np.float64)
    if not xyz.size:
        return None
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("预览点坐标应为有限的三列 XYZ。")
    labels, ids = np.asarray(data["class_id"]), np.asarray(data["point_id"])
    if (labels.shape != (len(xyz),) or labels.dtype.kind not in "iu" or
            labels.min() < 0 or labels.max() >= len(LABEL_NAMES)):
        raise ValueError("预览类别须与点逐行对应，类别编号为 0 至 7。")
    if ids.shape != (len(xyz),) or ids.dtype.kind not in "iu" or ids.min() < 0:
        raise ValueError("预览点号须与点逐行对应。")
    return xyz, labels.astype(np.uint8, copy=True), ids.copy()


def _prepare(before, after, axes):
    """Use one metric frame so a translation, rotation or scale change stays visible."""
    samples = (_sample(before), _sample(after))
    first = next((p for p in samples if p is not None), None)
    if first is None:
        return None, None
    basis = np.array(axes, dtype=np.float64, copy=True)
    if (basis.shape != (3, 3) or not np.isfinite(basis).all() or
            not np.allclose(basis @ basis.T, np.eye(3), rtol=1e-5, atol=1e-5)):
        raise ValueError("预览坐标轴需要沿程、横向和竖直三个正交单位向量。")

    # Subtract a common origin before converting georeferenced values to float32.
    origin = first[0][0]
    local = [None if p is None else np.einsum("ij,kj->ik", p[0] - origin, basis)
             for p in samples]
    present = [points for points in local if points is not None]
    lo = np.min([p.min(axis=0) for p in present], axis=0)
    hi = np.max([p.max(axis=0) for p in present], axis=0)
    mid = lo + (hi - lo) * .5
    center = origin + mid @ basis
    radius = float(np.linalg.norm(hi - lo)) * .5 or .5

    def scene(sample, points):
        if sample is None:
            return None
        _, codes, ids = sample
        counts = np.bincount(codes, minlength=len(LABEL_NAMES))
        return Scene(xyz=(points - mid).astype(np.float32), rows=np.arange(len(ids)),
                     ids=ids, codes=codes, world_center=center, basis=basis, radius=radius,
                     total_count=len(ids), marked_count=len(ids) - int(counts[0]),
                     candidate_count=0, class_counts={k: int(counts[k]) for k in FACILITY_IDS})

    return tuple(scene(p, q) for p, q in zip(samples, local))


def _extents(scenes, camera):
    """Fit the union in projection. A long tunnel can still fill the end view."""
    right, up, _ = view_basis(camera.yaw, camera.elevation)
    def limit(axis):
        return max(float(np.abs(np.einsum("ij,j->i", scene.xyz, axis)).max())
                   for scene in scenes if scene is not None)
    return limit(right), limit(up)


def _fit(camera, extents, radius, width, height):
    half_x, half_y = extents
    ratios = [span / extent for span, extent in ((width-1, half_x), (height-1, half_y))
              if extent > 1e-8 * radius]
    factor = min(ratios) * radius / (min(width, height)-1) if ratios else 1.
    return replace(camera, zoom=camera.zoom * factor)


class Comparison:
    """A self-packing preview. All methods run on the Tk thread."""

    def __init__(self, parent):
        self.frame = frame = tk.Frame(parent, bg=PANEL)
        frame.pack(expand=True, fill="both")
        self._timer = self._drag = None
        self._dead = False
        self._photos = []
        self._scenes = (None, None)
        self._preset = "断面"
        self.camera = Camera(*_VIEWS[self._preset])
        bar = tk.Frame(frame, bg=PANEL, padx=9, pady=5)
        bar.pack(fill="x")
        tk.Label(bar, text="联动预览", bg=PANEL, fg=LIGHT, font=(FONT, -14, "bold")
                 ).pack(side="left", padx=(1, 12))
        self.buttons = {}
        for name in (*_VIEWS, "复位"):
            action = self.reset if name == "复位" else lambda key=name: self.preset(key)
            b = ttk.Button(bar, text=name, width=0, style="Plot.TButton",
                           command=action, cursor="hand2")
            b.pack(side="left", padx=(6 if name == "复位" else 1, 1))
            self.buttons[name] = b
        self.zoom_label = tk.Label(bar, bg=PANEL, fg=MINT, font=("Segoe UI", -12, "bold"))
        self.zoom_label.pack(side="right", padx=(8, 2))
        self.hint = tk.Label(bar, bg=PANEL, fg=FOG, font=(FONT, -12), anchor="e", width=1)
        self.hint.pack(side="right", fill="x", expand=True)
        self.canvas = cv = tk.Canvas(frame, bg=_BG, height=170, width=1,
                                     bd=0, highlightthickness=0)
        cv.pack(expand=True, fill="both")
        cv.bind("<Configure>", self._schedule)
        cv.bind("<ButtonPress-1>", lambda e: self._start(e, "rotate"))
        cv.bind("<ButtonPress-3>", lambda e: self._start(e, "pan"))
        for key in (1, 3):
            cv.bind(f"<B{key}-Motion>", self._motion)
            cv.bind(f"<ButtonRelease-{key}>", self._stop)
        cv.bind("<MouseWheel>", self._wheel)
        cv.bind("<Button-4>", lambda e: self._wheel(e, 1))
        cv.bind("<Button-5>", lambda e: self._wheel(e, -1))
        cv.bind("<Double-Button-1>", self.reset)
        frame.bind("<Destroy>", self._dispose, add="+")
        self.clear("选择样本后可对比原始点云与增强结果")

    def set_data(self, before, after, axes):
        """Set independent display samples. Either side may be absent or empty."""
        scenes = _prepare(before, after, axes)
        if not any(scenes):
            self.clear("当前样本没有可预览的点")
            return
        self._drag = None
        self._scenes = scenes
        self.canvas.configure(cursor="fleur")
        for b in self.buttons.values():
            b.state(["!disabled"])
        self.reset()

    def clear(self, message):
        self._drag = None
        self._scenes = (None, None)
        self._message = message or "暂无预览"
        self._photos.clear()
        self.canvas.delete("all")
        self.canvas.configure(cursor="arrow")
        self.hint.configure(text="")
        self.zoom_label.configure(text="")
        for b in self.buttons.values():
            b.configure(style="Plot.TButton")
            b.state(["disabled"])
        self._schedule()

    def preset(self, name):
        self._preset = name
        return self.reset()

    def reset(self, event=None):
        self._drag = None
        if any(self._scenes):
            self.camera = Camera(*_VIEWS[self._preset])
            self._limits = _extents(self._scenes, self.camera)
            self._schedule()
        return "break"

    def _layout(self):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        w = (width - 1) // 2
        return width, height, w, height - _HEADER - _LEGEND

    def _offset(self, event):
        width, _, w, h = self._layout()
        if not any(self._scenes) or not _HEADER <= event.y < _HEADER+h:
            return None
        x = event.x if event.x < w else event.x - (width - w)
        if not 0 <= x < w:
            return None
        return x - (w-1)*.5, event.y - _HEADER - (h-1)*.5

    def _start(self, event, kind):
        if self._offset(event) is not None:
            self._drag = kind, event.x, event.y, self.camera
        return "break"

    def _motion(self, event):
        if self._drag is None:
            return
        kind, x, y, camera = self._drag
        dx, dy = event.x - x, event.y - y
        if kind == "rotate":
            self.camera = replace(camera, yaw=(camera.yaw - .45*dx + 180) % 360 - 180,
                                  elevation=max(-90., min(90., camera.elevation + .4*dy)))
        else:
            self.camera = replace(camera, pan_x=camera.pan_x+dx, pan_y=camera.pan_y+dy)
        self._schedule()
        return "break"

    def _stop(self, event):
        self._drag = None
        return "break"

    def _wheel(self, event, steps=None):
        offset = self._offset(event)
        if offset is None:
            return
        if steps is None:
            if not event.delta:
                return "break"
            steps = math.copysign(min(4, max(1, abs(event.delta)/120)), event.delta)
        self.camera = _zoom_at(self.camera, 1.2**steps, *offset)
        self._schedule()
        return "break"

    def _schedule(self, event=None):
        # Coalesce drag/resize bursts. Only draw the current pair and camera.
        if self._timer is None and not self._dead:
            self._timer = self.frame.after(15, self._paint)

    def _dispose(self, event):
        if event.widget is not self.frame:
            return
        self._dead = True
        if self._timer is not None:
            self.frame.after_cancel(self._timer)
            self._timer = None
        self._photos.clear()
        self._scenes = (None, None)

    def _paint(self):
        self._timer = None
        if self._dead:
            return
        cv = self.canvas
        width, height, w, h = self._layout()
        if min(w, h) < 16:
            return
        cv.delete("all")
        self._photos.clear()
        first = next((s for s in self._scenes if s is not None), None)
        if first is None:
            cv.create_text(width/2, height/2, text=self._message, width=width-48, justify="center",
                           fill=FOG, font=(FONT, -14))
            return
        view = self.camera
        current = self._preset if (view.yaw, view.elevation) == _VIEWS[self._preset] else "三维"
        for key, button in self.buttons.items():
            button.configure(style="PlotOn.TButton" if key == current else "Plot.TButton")
        self.zoom_label.configure(text=f"{view.zoom:.2f}×")
        self.hint.configure(text="左拖旋转    右拖平移    滚轮缩放" if width >= 530
                            else "拖动旋转    滚轮缩放")
        camera = _fit(view, self._limits, first.radius, w, h)
        cv.create_rectangle(0, 0, width, _HEADER, fill=TOOL, outline="")
        for i, scene in enumerate(self._scenes):
            x = i * (width-w)
            title, color = ("原始点云", LIGHT) if i == 0 else ("增强结果", MINT)
            cv.create_text(x+12, _HEADER/2, text=title, fill=color, anchor="w",
                           font=(FONT, -13, "bold"))
            if scene is None:
                cv.create_text(x+w/2, _HEADER+h/2, text="暂无原始点" if not i else "没有可显示的增强点",
                               fill=FOG, font=(FONT, -13))
                continue
            cv.create_text(x+w-12, _HEADER/2, text=f"预览 {scene.sample_count:,} 点",
                           anchor="e", fill=FOG, font=(FONT, -12))
            photo = tk.PhotoImage(master=cv, data=render_scene(scene, w, h, camera), format="PPM")
            self._photos.append(photo)
            cv.create_image(x, _HEADER, anchor="nw", image=photo)
            self._scale(x+w-12, _HEADER+h-12, w, pixels_per_unit(scene, w, h, camera))
        cv.create_rectangle(w, 0, width-w, height-_LEGEND, fill=EDGE, outline="")
        cv.create_rectangle(0, height-_LEGEND, width, height, fill=PANEL, outline="")
        for k, label in enumerate(LABEL_NAMES):
            x = (k+.5) * width / len(LABEL_NAMES)
            y = height - _LEGEND/2
            cv.create_oval(x-19, y-4, x-11, y+4, fill=_COLORS[k], outline="")
            cv.create_text(x-6, y, text=label, anchor="w", fill=LIGHT, font=(FONT, -12))

    def _scale(self, x, y, w, scale):
        distance, length = _scale_step(scale, min(84, w*.26))
        cv = self.canvas
        cv.create_rectangle(x-max(length+7, 92), y-25, x+6, y+6, fill=PANEL, outline=EDGE)
        cv.create_text(x, y-5, text=f"{distance:.3g} 源单位", fill=FOG, font=(FONT, -11), anchor="se")
        cv.create_line(x-length, y-3, x-length, y, x, y, x, y-3, fill=LIGHT)
