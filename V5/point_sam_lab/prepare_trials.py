"""Paths for viewer snapshots and optional local research fixtures."""
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
ROOT = LAB.parent
sys.path.insert(0, str(ROOT))
DATA = LAB / "inputs"


def paths():
    return {"blk_pilot":ROOT/"benchmarks/point_sam_pilot/right_wall.npz",
            "blk_forward":DATA/"blk_forward.npz","rtc_wall":DATA/"rtc_wall.npz",
            "blk_support":DATA/"blk_support.npz"}
