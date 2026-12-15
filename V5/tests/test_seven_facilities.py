"""Seven-class snapshots, neighbour ownership and partially occluded pipes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.annotations import V31_LABEL_NAMES, LABEL_NAMES, AnnotationError
from src.auto_jobs import FACILITIES, _Neighbourhood, read_batch, read_ids, run_batch
from src.pipe_facilities import detect_pipes
from src.point_cache import open_cloud
from src.review import ReviewStore, make_scope
from test_auto_jobs import TinyCloud


def occluded_pipes(seed, gap=.17):
    """Two pipes and a transverse hanger, with different occlusion widths."""
    rng=np.random.default_rng(seed)
    rows=[]
    def shape(s,u,h,category):
        rows.append(np.stack([s,u,h,np.full_like(s,category)],axis=-1).reshape(-1,4))
    for sign in (1,-1):
        t=np.linspace(-.9,.9,184)
        if sign>0:
            t=t[(t<-.045)|(t>gap)]
        s,theta=np.meshgrid(t,np.linspace(-1.15,1.15,14))
        r=rng.uniform(.016,.039)
        shape(s,sign*(2.13-r*np.cos(theta)),.22+r*np.sin(theta)+.002*s,1)
        s,h=np.meshgrid(np.linspace(-.9,.9,132),np.linspace(-1.7,1.7,320))
        shape(s,sign*np.sqrt(2.5**2-h**2),h,0)
    s,u=np.meshgrid(np.linspace(.01,.042,9),np.linspace(2.00,2.45,92))
    shape(s,u,.151+(u-2.0)*.018,0)
    # An unrelated compact curved part seen at one station only.
    s,t=np.meshgrid(np.linspace(.01,.048,9),np.linspace(-1.23,1.23,19))
    shape(s,1.94-.035*np.cos(t),-.25+.035*np.sin(t),0)
    data=np.vstack(rows)
    data[:,1:3]+=rng.normal(0,.0011,(len(data),2))
    data=data[rng.random(len(data))>.24]
    return dict(s=data[:,0],u=data[:,1],h=data[:,2],id=np.arange(1,len(data)+1,dtype=np.uint32),
                _core=abs(data[:,0])<.20),data[:,3].astype(bool)


class SevenClasses(TestCase):
    def test_upgrade_v31_preserves_approved_receipt_and_draft(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            pts=base/"demo.pts"
            pts.write_text("12\n"+"".join(f"{i/10} 0 1 55\n" for i in range(12)))
            cloud=open_cloud(pts,base/"cache")
            def open_store():
                store=ReviewStore(base,cloud.fingerprint,cloud.count)
                store.bind(cloud)
                return store
            scope=make_scope(cloud,cloud.s_range)
            old=open_store()
            with patch("src.annotations.LABEL_NAMES",V31_LABEL_NAMES):
                old.accept_auto([1,2],scope,5,"甲",{"key":"previous"},"乙")
                old.store_draft(scope,4,[3,4])
                old.save()
            saved=old.path.read_bytes()
            s=open_store()
            self.assertEqual(s.path.read_bytes(), saved)
            self.assertEqual(s._loaded_meta["classes"],list(V31_LABEL_NAMES))
            np.testing.assert_array_equal(s.read_draft(s.drafts[0]),[3,4])
            self.assertTrue(s.locked([1,2]).all())
            with self.assertRaises(AnnotationError):
                s.accept_auto([1],scope,6,"甲",{"key":"locked"},"乙")
            for k in (2,3,6,7):
                s.accept_auto([k+3],scope,k,"甲",{"key":"new"+str(k)},"乙")
            current=open_store()
            self.assertEqual(current._loaded_meta["classes"],list(LABEL_NAMES))
            self.assertTrue(current.locked([1,2,5,6,9,10]).all())
            self.assertEqual(current.get([1,2,5,6,9,10]).tolist(),[5,5,2,3,6,7])

    def test_sparse_singletons_do_not_pollute_future_context(self):
        c=TinyCloud([[s,1.,1.] for s in (.1,.2,.3,.65,.92,.95,1.1,1.4,1.5,1.65)])
        with TemporaryDirectory() as tmp:
            folder=run_batch(c,Path(tmp),c.s_range,"整份点云",FACILITIES)
            rows=read_batch(folder,c)["rows"]
            self.assertEqual(sum(x["details"]["target_points"] for x in rows[::7]),c.count)
            self.assertEqual(len(rows),28)
            self.assertFalse(any(read_ids(folder,x,c.count).size for x in rows))

    def test_single_and_batch_consistency_for_sampling_boundary_and_noise(self):
        c=TinyCloud([[s,1.,1.] for s in np.r_[np.linspace(0,2,120001),.4,.9,1.1]])
        spans=[(0.,.2),(.2,.55),(.55,.90),(.90,1.2),(1.2,2.)]
        hidden=np.array([3,85052],dtype=np.uint32)
        reader=_Neighbourhood(c,spans,hidden,None)
        for j in (0,2,4):
            p=reader.read(j)
            q=_Neighbourhood(c,[spans[j]],hidden,None).read(0)
            for k in ("s","u","h","id","_core"):
                np.testing.assert_array_equal(p[k],q[k])
            self.assertFalse(np.isin(p["id"],hidden).any())
            self.assertEqual(np.unique(p["id"]).size,len(p["id"]))
            self.assertLessEqual((~p["_core"]).sum(),80000)

    def test_local_occlusion_does_not_pull_in_the_support(self):
        p,truth=occluded_pipes(907)
        mask,stats=detect_pipes(p,5.)
        target=truth&p["_core"]
        self.assertGreater(mask[target].mean(),.94)
        self.assertFalse(mask[~truth].any())
        self.assertGreater(stats["pipe_context_recovered"],0)
