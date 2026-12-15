"""Wall detail navigation and one-shot transverse band picking for the Tk viewer."""
from .side_detail import wall_bounds, wall_mask


TITLES = {"overview":"全段概览","section":"本段全宽","left":"左壁详图","right":"右壁详图",
          "custom":"自选壁带","example":"邻管示例"}


class SideControls:
    def _side_init(self):
        self.side_mode = "overview"
        self.side_region = None
        self._picking_band = False
        self._band_drag = None
        self._side_count = None
        self._demo_extent = None
        self._cross_full_paint = None
        # Centre (s,h) and source units per screen pixel. None requests a fit.
        self._side_camera = None

    def _active_side_mode(self):
        if getattr(self, "_example", False):
            return "example"
        mode = getattr(self,"side_mode","overview")
        ed = getattr(self,"editor",None)
        if mode=="overview" and ed is not None and ed.mode!="browse":
            return "section"
        return mode

    def side_filter_title(self):
        mode=self._active_side_mode()
        region=getattr(self,"side_region",None)
        if mode=="custom" and region is not None:
            side="右侧" if region[1]<0 else "左侧" if region[0]>0 else "跨中心"
            return side+"自选带"
        return TITLES[mode]

    def _wall_width(self):
        return (getattr(self.cloud,"alignment",None) or {}).get("quality",{}).get("median_section_width")

    def view_side_mask(self, part):
        if self._active_side_mode()=="example":
            from .viewer import _side_wall_mask
            return _side_wall_mask(part)
        return wall_mask(part,self._active_side_mode(),getattr(self,"side_region",None),self._wall_width())

    side_filter_mask = view_side_mask

    def sync_side_hints(self):
        sync=getattr(self,"_sync_scene3d",None)
        if sync is not None:
            sync()
        if not hasattr(self,"side_title"):
            return
        self._sync_sam()
        mode=self._active_side_mode()
        title=self.side_filter_title()
        self.side_title.set("侧视 · "+title)
        picking=getattr(self,"_picking_band",False)
        for m,btn in self.side_buttons.items():
            active=m==mode or (m=="custom" and picking)
            btn.configure(style="PlotOn.TButton" if active else "Plot.TButton")
        if picking:
            self.cross_hint.set("在断面拖框限定横距 u 与高度 h，Esc 取消。")
            self.side_hint.set("在右图框取要展开的壁带，松开即显示侧视。")
        elif mode=="overview":
            self.side_hint.set("拖选区段，双击某处看详图，或点上方左壁、右壁。")
        else:
            count=getattr(self,"_side_count",None)
            suffix=(f" · {count:,} 点" if count is not None else "")
            if getattr(self,"editor",None) is not None and self.editor.mode!="browse":
                self.side_hint.set(TITLES[mode]+suffix+" · 左键标注，滚轮缩放，右键平移。")
            else:
                self.side_hint.set(TITLES[mode]+suffix+" · 滚轮缩放，拖动平移。")
        if not picking:
            if getattr(self,"editor",None) is not None and self.editor.mode!="browse":
                self.cross_hint.set("左键标注，滚轮缩放，右键平移。")
            else:
                self.cross_hint.set("横纵等比 · 滚轮缩放，拖动平移。")
                if mode=="custom" and self.side_region:
                    u0,u1,h0,h1=self.side_region
                    self.cross_hint.set(f"侧视范围   u {u0:.2f} 至 {u1:.2f}，h {h0:.2f} 至 {h1:.2f}")
        if hasattr(self,"cross_canvas"):
            editing=getattr(self,"editor",None) is not None and self.editor.mode!="browse"
            self.cross_canvas.configure(cursor="crosshair" if picking or editing else "fleur")
            self.side_canvas.configure(cursor="crosshair" if mode=="overview" or editing else "fleur")

    def set_side_mode(self,mode,region=None):
        if mode not in ("overview","section","left","right","custom"):
            raise ValueError(mode)
        if self.cloud is None or not self.current_interval:
            return False
        if mode=="custom":
            if region is None: return self.pick_side_band()
            region=wall_bounds(mode,region)
        if (getattr(self,"side_mode","overview")==mode and self._active_side_mode()==mode
                and (mode!="custom" or region==self.side_region)):
            self._cancel_pick()
            self.fit_side()
            return True
        ed=getattr(self,"editor",None)
        if ed is not None and not ed.before_side_change():
            return False
        was_example=self._example
        self._cancel_pick()
        self._pan=self._drag=None
        self.side_mode=mode
        self._side_camera=None
        self._side_count=None
        self.side_region=region if mode=="custom" else None
        self._example=False
        if was_example and mode!="custom":
            self._base["cross"]=self._bound["cross"]=None
        if mode=="overview" and ed is not None and ed.mode!="browse":
            ed.set_mode("browse")
        self._bound["side"]=self._base["side"]=None
        self._empty("side","正在生成"+TITLES[mode]+"…")
        self._schedule("side",0)
        self._schedule("cross",0)
        self.sync_side_hints()
        if was_example:
            self.state_var.set(f"{self._cache_msg}   ·   当前显示{self.side_filter_title()}。")
        return True

    def fit_side(self):
        self._reset("side")

    def side_zoom(self,factor):
        if self._active_side_mode()=="overview" and factor<1:
            # The dedicated [+] button opens the segment already marked on the
            # overview. Scrolling on the plot remains anchored under the cursor.
            self.set_side_mode("section")
            return
        b=self._bound["side"]
        if b:
            self._zoom_at("side",factor,(b[0]+b[1])/2,(b[2]+b[3])/2)

    def pick_side_band(self):
        if self.current_section is None or getattr(self.cloud,"is_preview",True) or self.cross_detail!="full":
            self.state_var.set("请等当前区段的全密度横断面画好后，再点“框取壁带”。")
            return False
        self._cancel_pick()
        self._picking_band=True
        self._pan=self._drag=None
        self.sync_side_hints()
        if hasattr(getattr(self,"editor",None),"refresh"):
            self.editor.refresh()
        return True

    def _cancel_pick(self):
        was_picking=getattr(self,"_picking_band",False)
        self._picking_band=False
        self._band_drag=None
        if hasattr(self,"cross_canvas"):
            self.cross_canvas.delete("band-gesture")
        self.sync_side_hints()
        if was_picking and hasattr(getattr(self,"editor",None),"refresh"):
            self.editor.refresh()

    def _escape(self):
        if getattr(self,"_picking_band",False):
            self._cancel_pick()
        elif hasattr(self,"desk"):
            self.desk.cancel()
        else:
            self.editor.clear()
        return "break"

    def _pick_pointer(self,action,e):
        from .viewer import _pixels, _clamp
        cv=self.cross_canvas
        w,h=_pixels(cv)
        x,y=_clamp(e.x,58,58+w-1),_clamp(e.y,18,18+h-1)
        if action=="start":
            stamp=getattr(self,"_cross_full_paint",None)
            if ((x,y)!=(e.x,e.y) or self.current_section is None or self.cross_detail!="full"
                    or not stamp or stamp[0] is not self.current_section or
                    stamp[1:]!=(self._bound["cross"],w,h)):
                self.state_var.set("请在已显示的全密度横断面坐标框内开始拖动。")
                return
            self._band_drag=(x,y,self._bound["cross"],self.current_section)
        drag=self._band_drag
        if drag is None: return
        x0,y0,b,part=drag
        if self._bound["cross"]!=b or self.current_section is not part:
            self._cancel_pick()
            return
        cv.delete("band-gesture")
        if action=="move":
            cv.create_rectangle(x0,y0,x,y,outline="#66f0d6",width=2,dash=(5,3),tags="band-gesture")
        if action=="finish":
            self._band_drag=None
            if abs(x-x0)<3 or abs(y-y0)<3:
                self.cross_hint.set("框太小，请再拖一次，或按 Esc 取消。")
                return
            u0,h0=self._world("cross",x0,y0)
            u1,h1=self._world("cross",x,y)
            self._cancel_pick()
            self.set_side_mode("custom",(u0,u1,h0,h1))

    def _draw_wall(self,cv,b,w,h):
        """Outline the selected region without hiding cross-sectional points."""
        mode=self._active_side_mode()
        if mode not in ("left","right","custom","example"):
            return
        box=self._demo_extent if mode=="example" else wall_bounds(mode,self.side_region,self._wall_width())
        if box is None: return
        u0,u1=max(box[0],b[0]),min(box[1],b[1])
        h0,h1=max(box[2],b[2]),min(box[3],b[3])
        if u0>u1 or h0>h1:
            cv.create_text(64,24,anchor="nw",text="壁带在视野外 · 适配可复位",
                           fill="#76f3d7",tags="side-wall",font=("Microsoft YaHei UI",9))
            return
        xx=lambda u:58+(w-1)*(u-b[0])/(b[1]-b[0])
        yy=lambda y:18+(h-1)*(b[3]-y)/(b[3]-b[2])
        cv.create_rectangle(xx(u0),yy(h1),xx(u1),yy(h0),outline="#69f1d6",width=2,
                            dash=(6,3),tags="side-wall")
        label={"left":"左壁","right":"右壁","custom":"侧视壁带","example":"示例点范围"}[mode]
        if xx(u1)-xx(u0)>70 and yy(h0)-yy(h1)>18:
            tx,ty,anchor=xx(u0)+4,yy(h1)+2,"nw"
        else:
            # A narrow band can be just a few pixels. Put its label beside it.
            right_space=xx(u1)<58+w-76
            tx=xx(u1)+7 if right_space else xx(u0)-7
            ty=min(18+h-18,yy(h1))
            anchor="nw" if right_space else "ne"
        cv.create_text(tx,ty,text=label,anchor=anchor,fill="#95ffdf",tags="side-wall",
                       font=("Microsoft YaHei UI",9,"bold"))
