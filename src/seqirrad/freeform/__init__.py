"""Reader and exact trace for the Experiment 5 two-zone lens format."""
import hashlib
import json
from pathlib import Path

import numpy as np
from .trace import ForwardTracer, STATUS


def load_pair(s1_path, s2_path, geometry_path):
    """Load a matching cubic NURBS / spherical CSRBF pair in the supported geometry."""
    layout = json.loads(Path(geometry_path).read_text(encoding="utf-8-sig"))
    expected = {"wave_center_mm": [0, 0, 0], "z_target": 100, "z_source": -30,
                "n_glass": 1.5, "n_air": 1, "input_radius_mm": 3}
    for key, value in expected.items():
        if layout.get(key) != value:
            raise ValueError(f"Unsupported geometry: {key} must be {value}")
    curves = np.asarray(layout["target_boundary_coefficients_mm"], dtype=float)
    if curves.shape != (4, 2) or not np.isfinite(curves).all():
        raise ValueError("Expected four finite (a, b) boundaries r=a+b*cos(6 theta)")
    if np.any(curves[:, 0] <= abs(curves[:, 1])) or np.any(np.diff(curves[:, 0]) <= abs(np.diff(curves[:, 1]))):
        raise ValueError("Expected four positive, strictly nested boundaries")
    with np.load(s1_path, allow_pickle=False) as f:
        s1 = dict(f)
    with Path(s2_path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if str(s1["S2_sha256"]) != digest:
            raise ValueError("S2 does not match the SHA-256 stored in S1")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as f:
            s2 = dict(f)
    seam = float(s1["seam_radius_mm"])
    if not (0 < seam < 3 and np.isclose(seam, s2["seam_radius_mm"], rtol=0, atol=1e-12)):
        raise ValueError("Inconsistent source seam")
    if s1["source_radius_mm"] != 3 or s1["degree"] != 3 or any(
        not np.all(s1[f"weights_{r}"] == 1) for r in (1, 2)
    ):
        raise ValueError("Expected 3 mm pupil and cubic unit-weight S1")
    return ForwardTracer(s1, s2, curves, seam, grid_step_mm=.08), curves
