import unittest

import numpy as np

from seqirrad import Interface, plane, trace_sequence
from seqirrad.cli import slab_batch


class SequenceTests(unittest.TestCase):
    def test_oblique_slab_matches_analytic_position_and_exit_angle(self):
        hits, expected = slab_batch(np.array([[0., 0.], [.1, .2], [-.4, .3]]))
        np.testing.assert_array_equal(hits["valid"], True)
        np.testing.assert_allclose(hits["target_xy"], expected, atol=1e-12, rtol=0)
        angle = np.deg2rad(20.)
        np.testing.assert_allclose(hits["k_out"][:, 0], np.sin(angle), atol=1e-14)

    def test_finite_aperture_and_prescribed_order(self):
        front = Interface(plane((0, 0, 1), (0, 0, 1), radius=1.))
        back = Interface(plane((0, 0, 2), (0, 0, 1)))
        p = [[0., 0., 0.], [1.1, 0., 0.]]
        result = trace_sequence(p, (0, 0, 1), [front, back], detector_z=3.)
        np.testing.assert_array_equal(result["status"], [0, 1])
        self.assertTrue(np.isnan(result["target_xy"][1]).all())
        swapped = trace_sequence(p[:1], (0, 0, 1), [back, front], detector_z=3.)
        self.assertEqual(swapped["status"][0], 1)

    def test_total_internal_reflection_and_missed_detector(self):
        surface = Interface(plane((0, 0, 1), (0, 0, 1)), 1.5, 1.)
        r = trace_sequence([[0., 0., 0.]], (.9, 0., np.sqrt(.19)), [surface], detector_z=3.)
        self.assertEqual(r["status"][0], 2)
        r = trace_sequence([[0., 0., 0.]], (0, 0, 1), [], detector_z=-1.)
        self.assertEqual(r["status"][0], 4)
