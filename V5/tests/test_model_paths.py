from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import hashlib
import os
from unittest.mock import Mock, patch

from src.model_paths import lab_dependency, choose_device, verify_checkpoint


class ModelPathsTest(unittest.TestCase):
    def test_prefers_local_then_shared_release_weight(self):
        with TemporaryDirectory() as td:
            base=Path(td)
            lab=base/"V2"/"point_sam_lab"
            rel=Path("weights/model.safetensors")
            local=lab/rel
            original=base/"V1"/"point_sam_lab"/rel
            self.assertEqual(lab_dependency(lab,rel),local)
            original.parent.mkdir(parents=True)
            original.touch()
            self.assertEqual(lab_dependency(lab,rel),original)
            local.parent.mkdir(parents=True)
            local.touch()
            self.assertEqual(lab_dependency(lab,rel),local)

    def test_custom_lab_is_isolated(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            other=root/"experiment"/"lab"
            rel=Path("env/Scripts/python.exe")
            original=root/"V1"/"point_sam_lab"/rel
            original.parent.mkdir(parents=True)
            original.touch()
            self.assertEqual(lab_dependency(other,rel),other/rel)

    @patch.dict(os.environ, {}, clear=True)
    def test_v3_shared_and_configured_locations(self):
        with TemporaryDirectory() as td:
            base = Path(td)
            lab = base/"V3"/"point_sam_lab"
            for name, rel in (("POINT_SAM_PYTHON","env/Scripts/python.exe"),
                              ("POINT_SAM_WEIGHTS","weights/model.safetensors")):
                release = base/"V1"/"point_sam_lab"/rel
                release.parent.mkdir(parents=True)
                release.touch()
                self.assertEqual(lab_dependency(lab, rel), release)
                configured = base/"另一处模型目录"/rel
                os.environ[name] = str(configured)
                self.assertEqual(lab_dependency(lab, rel), configured)

    def test_checkpoint_content_not_just_length(self):
        with TemporaryDirectory() as td:
            path = Path(td)/"demo.safetensors"
            path.write_bytes(b"good")
            expected = hashlib.sha256(b"good").hexdigest()
            with patch.dict(os.environ, {"POINT_SAM_SHA256":expected}):
                self.assertEqual(verify_checkpoint(path), expected)
                path.write_bytes(b"oops")
                with self.assertRaisesRegex(ValueError,"校验失败"):
                    verify_checkpoint(path)

    def test_gpu_detection(self):
        cuda = Mock()
        cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "双图框选"):
            choose_device(cuda)
        self.assertEqual(choose_device(cuda, "cpu"), "cpu")
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 1
        self.assertEqual(choose_device(cuda), "cuda:0")
        with self.assertRaisesRegex(ValueError, "不可用"):
            choose_device(cuda, "cuda:1")
        cuda.device_count.return_value = 2
        cuda.mem_get_info.side_effect = [(220,1024),(900,1024)]
        self.assertEqual(choose_device(cuda), "cuda:1")
        self.assertEqual(choose_device(cuda, "cuda:0"), "cuda:0")
