"""Synthetic external pair: planar S1 and concentric, zero-coefficient spherical S2."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from seqirrad.freeform import load_pair


class ExternalPairTests(unittest.TestCase):
    def test_known_first_hit_and_paired_model_check(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            s1, s2, layout = (root / n for n in ("s1.npz", "s2.npz", "geometry.json"))
            layout.write_text(json.dumps({
                "wave_center_mm": [0, 0, 0], "z_source": -30, "z_target": 100,
                "n_glass": 1.5, "n_air": 1, "input_radius_mm": 3,
                "target_boundary_coefficients_mm": [[3, 0], [7, 0], [9, 0], [16, 0]],
            }), encoding="utf-8")
            np.savez(s2, center_directions=[[0., 0., 1.], [0., 0., 1.]], center_ring_id=[1, 2],
                     coefficients_mm=[0., 0.], reference_radius_mm=20., seam_radius_mm=1.5,
                     support_rad_by_ring=[.025, .025], sigma_rad_by_ring=[.006, .006], beta=1.)
            control = np.zeros((4, 4))
            np.savez(s1, S2_sha256=hashlib.sha256(s2.read_bytes()).hexdigest(), degree=3,
                     weights_1=np.ones_like(control), weights_2=np.ones_like(control),
                     half_width_mm_1=3.1, half_width_mm_2=3.1,
                     control_z_1=control, control_z_2=control, source_radius_mm=3., seam_radius_mm=1.5)
            tracer, _ = load_pair(s1, s2, layout)
            hits = tracer.trace_batch([[1., 0.], [2., 0.], [0., 0.]])
            np.testing.assert_array_equal(hits["status"], [0, 0, 3])
            np.testing.assert_array_equal(hits["ring_s2"], [1, 2, 0])
            np.testing.assert_allclose(hits["Q"][:2, 2], np.sqrt([399., 396.]), atol=1e-9, rtol=0)
            self.assertTrue(np.isfinite(hits["target_xy"][:2]).all())
            with s2.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_pair(s1, s2, layout)
