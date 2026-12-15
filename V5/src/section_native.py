"""Optional CPU projection of verified section runs. Never reads files itself."""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
from pathlib import Path

import numpy as np


@functools.lru_cache(maxsize=1)
def _kernel():
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    try:
        # This port mirrors the solver's operation order and batch convergence.
        # If alignment.py is revised, use that implementation until revalidated.
        directory = Path(__file__).resolve().parent
        source = (directory / "alignment.py").read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != "ec6a280359f0ddfc1774dbc908dc092175e44b7f89e2bd7f42bb2d971dd19990":
            return None
        dll = ctypes.CDLL(str(directory / "section_fast_x64.dll"))
        func = dll.section_v1
        ptr = ctypes.c_void_p
        func.argtypes = (ptr, ptr, ctypes.c_int, ptr, ctypes.c_double, ctypes.c_double,
                         ptr, ctypes.c_int, ptr)
        func.restype = ctypes.c_int
        return func
    except (OSError, AttributeError):
        return None


def section_kernel(model, prefilter, lo, hi):
    """Return an immutable, reentrant plan or None for the NumPy path."""
    kernel = _kernel()
    if kernel is None:
        return None
    line = model["kind"] == "line"
    config = np.array([*model["origin"], *model["direction"], *model["line"],
                       *model.get("slope_limit", (0., 0.)), *model.get("end_speed", (1., 1.))],
                      dtype=np.float64)
    if config.shape != (12,) or not np.isfinite(config).all():
        return None
    planes = knots = None
    count = 0
    if not line:
        count = len(model["q"])
        if count < 2 or count > 4096 or prefilter is None:
            return None
        knots = np.zeros((count, 10), dtype=np.float64)
        knots[:, 0], knots[:, 1] = model["q"], model["arc"]
        knots[:-1, 2:6], knots[:-1, 6:10] = model["coefs"]
        planes = np.asarray(prefilter.planes, dtype=np.float64)
        if planes.shape != (20,) or not np.isfinite(knots).all() or not np.isfinite(planes).all():
            return None

    def extract(rec):
        n = len(rec)
        if not (0 < n <= 131072 and rec.flags.c_contiguous and rec.flags.writeable
                and rec.dtype.itemsize == 32 and rec.dtype.names == ("x", "y", "z", "intensity", "id")):
            return None
        coords = np.empty((3, n), dtype=np.float64)
        size = kernel(config.ctypes.data, None if line else knots.ctypes.data, count,
                      None if line else planes.ctypes.data, lo, hi, rec.ctypes.data, n, coords.ctypes.data)
        if not 0 <= size <= n:
            return None
        if size < n // 2:
            # Do not keep full input pages alive for sparse output.
            rec = rec[:size].copy()
            coords = coords[:, :size].copy()
        return rec[:size], coords[0, :size], coords[1, :size], coords[2, :size]

    return extract
