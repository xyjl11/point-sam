"""Rendering is allowed to simplify transient views only. Never sample editor input."""
import gc
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np

from src import display, streaming
from src.editor_ui import Editor
from src.projection import raster_ppm
from src.selection import overlay_ppm


class RasterPrecision(unittest.TestCase):
    bounds=(-1.,1.,-1.,1.)

    def setUp(self):
        rng=np.random.default_rng(123)
        self.x,self.y=rng.normal(size=(2,14567))
        self.x[:6]=[-1,1,0,0,.25,.75]
        self.y[:6]=[-1,1,0,0,.75,.25]
        self.part={"u":self.x,"h":self.y}
        self.labels=rng.integers(0,8,len(self.x),dtype=np.uint8)
        self.picked=rng.random(len(self.x))>.9
        self.mask=self.x>-.6

    def test_full_raster_matches_numpy_with_conflicts_rounding_and_clip(self):
        cache=display.RasterCache()
        for mask in (None,self.mask):
            for wh in [(5,5),(371,269)]:
                args=(*wh,self.bounds)
                base=raster_ppm(self.x,self.y,*args,eligible=mask)
                for labels,sel,target in [(None,self.picked,0),(self.labels,None,None),
                                          (self.labels,self.picked,7),(self.labels,self.picked,None)]:
                    labels0=labels if mask is None or labels is None else np.where(mask,labels,0)
                    sel0=sel if mask is None or sel is None else sel & mask
                    expected=overlay_ppm(base,self.x,self.y,*args,labels0,sel0,target_label=target)
                    for low in (True,False):
                        overlay=self.part,labels,sel,target
                        actual=cache.draw(self.x,self.y,*args,mask,overlay=overlay,low_memory=low)
                        self.assertEqual(actual,expected)
                        if low:
                            self.assertIsNone(cache.pixels)
                        self.assertEqual(cache.draw(self.x,self.y,*args,mask,overlay=overlay,low_memory=low),expected)

    def test_overview_rows_independent_of_segment_overlay(self):
        x,y=self.x[:211],self.y[:211]
        args=(256,190,self.bounds)
        expected=overlay_ppm(raster_ppm(x,y,*args),self.x,self.y,*args,self.labels,self.picked,target_label=2)
        for lib in (None,display.native()):
            with patch.object(display,"native",return_value=lib):
                cache=display.RasterCache()
                self.assertEqual(cache.draw(x,y,*args,overlay=(self.part,self.labels,self.picked,2)),expected)

    def test_transient_drawing_never_replaces_complete_background(self):
        cache=display.RasterCache()
        original=self.picked.copy()
        args=(100,100,self.bounds)
        full=cache.draw(self.x,self.y,*args,self.mask)
        layer=self.part,self.labels,self.picked,3
        x,y,mask,overlay=display.sampled_view(self.x,self.y,self.mask,layer,"u",151)
        self.assertLessEqual(len(x),151)
        self.assertIs(overlay[0]["u"],x)
        self.assertEqual(len(mask),len(overlay[2]))
        cache.draw(x,y,*args,mask,overlay=overlay,temporary=True)
        self.assertIs(cache.draw(self.x,self.y,*args,self.mask),full)
        self.assertEqual(cache.hits,1)
        self.assertNotEqual(cache.draw(self.x,self.y,*args,~self.mask),full)
        self.assertEqual(cache.hits,1)
        np.testing.assert_equal(original,self.picked)

    def test_view_cache_releases_section_rows(self):
        cache=display.RasterCache()
        x,y=self.x.copy(),self.y.copy()
        row=weakref.ref(x)
        build=Mock(return_value=(self.bounds,None,None,None))
        cache.prepare(x,y,(1,),build)
        cache.prepare(x,y,(1,),build)
        build.assert_called_once()
        cache.draw(x,y,10,10,self.bounds)
        del x,y
        gc.collect()
        self.assertIsNone(row())

    def test_invalid_label_and_bounds_fail_closed(self):
        draw=display.RasterCache().draw
        self.labels[0]=255
        with self.assertRaises(ValueError):
            draw(self.x,self.y,50,50,self.bounds,overlay=(self.part,self.labels,None,2))
        with self.assertRaises(ValueError):
            draw(self.x,self.y,20,20,(0,0,0,1))

    def test_preview_cannot_select_or_commit(self):
        ed=Editor.__new__(Editor)
        ed.mode="box"
        ed.v=SimpleNamespace(_moving={"side":object()})
        ed.hint=Mock()
        self.assertTrue(ed.start("cross",None))
        self.assertFalse(ed.commit(overwrite=True))
        self.assertEqual(ed.hint.set.call_count,2)


class SectionReuse(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.path=self.root/"raw.bin"
        self.path.write_bytes(b"points")
        self.bank=streaming.SectionCache(False)
        self.cloud=SimpleNamespace(excluded_ids=object(),section_files=lambda *_:(self.path,))
        self.read=Mock(side_effect=lambda *a,**kw:{"id":np.arange(5)})

    def fetch(self,a=0,**kw):
        return self.bank.read(self.cloud,a,a+1,self.read,lambda:False,**kw)

    def test_reuse_readonly_invalidates_after_denoise_and_disk_change(self):
        a=self.fetch(warm=True)
        self.assertIs(a,self.fetch())
        self.assertEqual((self.bank.hits,self.bank.prefetched),(1,1))
        with self.assertRaises(ValueError):
            a["id"][0]=0
        self.cloud.excluded_ids=object()
        self.assertIsNot(a,self.fetch())
        self.path.write_bytes(b"new points")
        self.fetch()
        self.assertEqual(self.read.call_count,3)

    def test_cancel_or_changed_file_does_not_publish_partial_results(self):
        cancelled=Mock(side_effect=[False,True])
        with self.assertRaises(InterruptedError):
            self.bank.read(self.cloud,0,1,self.read,cancelled)
        self.assertFalse(self.bank.items)
        def damaged(*args,**kw):
            self.path.write_bytes(b"changed")
            return {"id":np.arange(5)}
        self.read.side_effect=damaged
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(self.bank.items)

    def test_distinct_page_ownership_and_lru(self):
        a=np.zeros((3,120),np.float64)
        self.assertEqual(streaming._owned_bytes({"s":a[0,:10],"u":a[1,:10]}),a.nbytes)
        self.bank.limit=80
        for i in (1,2,1,3):
            self.fetch(i)
        self.assertEqual(list(self.bank.items),[(1,2),(3,4)])
        self.assertLessEqual(self.bank.used,80)
        self.bank.limit=20
        self.fetch(4)
        self.assertEqual(self.bank.used,0)

    def test_modes_and_low_ram_detection(self):
        self.assertEqual(streaming.get_mode(self.root),"自适应")
        streaming.save_mode(self.root,"低内存")
        self.assertEqual(streaming.get_mode(self.root),"低内存")
        with self.assertRaises(ValueError):
            streaming.save_mode(self.root,"unknown")
        self.bank.set_budget(True)
        self.assertEqual(self.bank.limit,24*streaming.MIB)
        with patch.object(streaming,"ram_mib",return_value=(32768,2048)):
            self.assertTrue(streaming.economical("自适应"))
            self.assertFalse(streaming.economical("均衡"))
        with patch.object(streaming,"ram_mib",return_value=(16384,12288)):
            self.assertFalse(streaming.economical("自适应"))
            self.assertTrue(streaming.economical("低内存"))
