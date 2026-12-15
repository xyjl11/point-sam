import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from src import sam_bridge as bridge


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)/"含 空格的边界 & 样本"
        q=np.arange(7,dtype=float)
        self.part=dict(x=q+10,y=q+20,z=q+30,s=q,u=q-3,h=q+2,
                       intensity=np.arange(-8,-1,dtype=np.int32),
                       id=np.array([9,51,4,32,22,78,6],np.uint32))
        self.kw=dict(directory=self.root,source_path=self.root/"a & b.pts",source_sha256="e5"*32,
                     interval=(0.,6.),mode="section",bounds=None)

    def test_exact_rows_and_source_metadata(self):
        mask=self.part["u"]>=0
        p=bridge.write_snapshot(self.part,mask,**dict(self.kw,mode="left",bounds=(0.,np.inf,-np.inf,np.inf)))
        d,m=bridge.load_snapshot(p)
        self.assertEqual(m["wall_bounds"],[0.,None,None,None])
        self.assertEqual(m["source_name"],"a & b.pts")
        for key,src in {"point_id":"id","source_value":"intensity",**{k:k for k in "xyzsuh"}}.items():
            np.testing.assert_array_equal(d[key],self.part[src][mask])
            self.assertEqual(d[key].dtype,self.part[src].dtype)
        self.assertEqual(m["point_count"],4)
        self.assertEqual(p.stem,"roi_"+m["snapshot_id"])
        # Later host changes cannot mutate a previously written scene.
        self.part["id"][3]=11
        np.testing.assert_array_equal(bridge.load_snapshot(p)[0]["point_id"],[32,22,78,6])

    def test_invalid_inputs_never_publish(self):
        altered=dict(self.part,id=np.ones(7,np.uint32))
        for part,mask,kw in [
            (altered,None,self.kw),(self.part,np.zeros(7,bool),self.kw),
            (self.part,np.arange(7)<2,self.kw),(self.part,np.ones(5,bool),self.kw),
            (self.part,None,dict(self.kw,interval=(1,6))),
            (self.part,None,dict(self.kw,mode="custom",bounds=(0,6,0,20))),
            ({k:self.part[k] for k in "suh"},None,self.kw),
            (self.part,None,dict(self.kw,source_sha256="not-a-file-hash"))]:
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                bridge.write_snapshot(part,mask,**kw)
        self.assertFalse(self.root.exists())

    def test_invalid_archive(self):
        p=bridge.write_snapshot(self.part,None,**self.kw)
        d,m=bridge.load_snapshot(p)
        m["point_count"]+=1
        p2=self.root/"bad.npz";np.savez(p2,**d,meta_json=json.dumps(m))
        with self.assertRaises(ValueError):bridge.load_snapshot(p2)
        p2.write_bytes(b"PK\x03\x04junk")
        with self.assertRaises(ValueError):bridge.load_snapshot(p2)

    def test_failed_write_cleans_partial(self):
        with patch.object(np,"savez",side_effect=OSError("disk full")),self.assertRaises(OSError):
            bridge.write_snapshot(self.part,None,**self.kw)
        self.assertEqual(list(self.root.iterdir()),[])

    def test_discard_only_workspace_snapshot(self):
        p=bridge.write_snapshot(self.part,None,**self.kw)
        with self.assertRaises(ValueError):bridge.discard_snapshot(p)
        with patch.object(bridge,"SNAPSHOTS",self.root):
            with self.assertRaises(ValueError):bridge.discard_snapshot(self.root/"other_user_data.npz")
            bridge.discard_snapshot(p);bridge.discard_snapshot(p)
        self.assertFalse(p.exists())

    def test_launch_literal_args_and_local_cache(self):
        p=bridge.write_snapshot(self.part,None,**self.kw)
        lab=self.root/"试验 & 环境"
        for f in ["env/Scripts/python.exe","interactive_trial.py","weights/model.safetensors"]:
            file=lab/f;file.parent.mkdir(parents=True,exist_ok=True);file.touch()
        with patch.object(bridge,"LAB",lab),patch.object(subprocess,"Popen") as popen:
            self.assertIs(bridge.launch_trial(p),popen.return_value)
            args,kw=popen.call_args
            self.assertEqual(args[0],[str(lab/"env/Scripts/python.exe"),"-B",
                                     str(lab/"interactive_trial.py"),"--input",str(p.resolve())])
            self.assertFalse(kw.get("shell",False));self.assertEqual(kw["env"]["HF_HUB_OFFLINE"],"1")
            for field in ("TORCH_HOME","HF_HOME","TMP","XDG_CACHE_HOME"):
                self.assertTrue(Path(kw["env"][field]).is_relative_to(lab))

if __name__=="__main__":unittest.main()
