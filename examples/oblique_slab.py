"""Compare an oblique air/glass/air slab against the analytic Snell displacement."""
import numpy as np
from seqirrad import Interface, plane, trace_sequence

angle = np.deg2rad(20)
k = (np.sin(angle), 0., np.cos(angle))
origins = np.array([[0., 0., -10.], [0.5, 0.1, -10.]])
surfaces = [
    Interface(plane((0, 0, 0), (0, 0, 1)), n_in=1, n_out=1.5),
    Interface(plane((0, 0, 5), (0, 0, 1)), n_in=1.5, n_out=1),
]
hits = trace_sequence(origins, k, surfaces, detector_z=25.)
theta_g = np.arcsin(np.sin(angle)/1.5)
shift = 30*np.tan(angle) + 5*np.tan(theta_g)
expected = origins[:, :2] + [shift, 0.]
np.testing.assert_array_equal(hits["status"], 0)
np.testing.assert_allclose(hits["target_xy"], expected, atol=1e-12, rtol=0)
print("Detector coordinates (mm):", hits["target_xy"])
