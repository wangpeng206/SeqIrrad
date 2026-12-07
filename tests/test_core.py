import unittest
import numpy as np
from seqirrad.optics import trace_surface
from seqirrad.surfaces import PlanarRBF,SphericalRBF
from seqirrad.sampling import square_mesh,square_disk_mesh,shirley_chiu
from seqirrad.detector import Detector,conservative_pixels,sobol_pixels,FoldError,metrics,DetectorExtentError


class OpticalIdentities(unittest.TestCase):
    def test_snell_and_reversed_normal(self):
        theta=.25
        incident=np.array([[np.sin(theta),0,np.cos(theta)]])
        point=np.zeros((1,3))
        normal=np.array([[0.,0.,1.]])
        a=trace_surface(point,normal,incident,n_in=1.5,n_out=1.,plane_origin=(0,0,10))
        b=trace_surface(point,-normal,incident,n_in=1.5,n_out=1.,plane_origin=(0,0,10))
        self.assertTrue(a["valid"].all())
        self.assertAlmostEqual(a["outgoing"][0,0],1.5*np.sin(theta),places=14)
        np.testing.assert_allclose(a["uv"],b["uv"],atol=1e-14)
        angle=np.arcsin(1.5*np.sin(theta))
        self.assertAlmostEqual(a["uv"][0,0],10*np.tan(angle),places=13)

    def test_tir_and_backwards_plane(self):
        a=trace_surface(np.zeros((1,3)),[[0,0,1]],[[.9,0,np.sqrt(.19)]],n_in=1.5,n_out=1.)
        self.assertFalse(a["valid"][0])
        self.assertTrue(a["tir"][0])
        b=trace_surface(np.zeros((1,3)),[[0,0,1]],[[0,0,1]],plane_origin=(0,0,-1))
        self.assertFalse(b["valid"][0])

    def test_reflection_tilted_plane(self):
        # A 45-degree mirror sends +z to +x. Plane x=10 uses axes y,z.
        n=np.array([[-1,0,1.]])/np.sqrt(2)
        result=trace_surface([[0,2,3]],n,[[0,0,1]],mode="reflect",
                             plane_origin=(10,0,0),plane_u=(0,1,0),plane_v=(0,0,1))
        self.assertTrue(result["valid"][0])
        np.testing.assert_allclose(result["uv"],[[2,3]],atol=1e-13)


class SurfaceIdentities(unittest.TestCase):
    def test_planar_jets_against_finite_differences(self):
        centers=np.array([[-.2,0],[.3,.1],[.1,-.25],[0,0]])
        surface=PlanarRBF(centers,[.2,-.1,.3,.5],.4,1.,1.)
        xy=np.array([[.12,.08],[-.1,.04],[0.,0.]])
        h=1e-5
        values=surface.evaluate(xy,2)
        dx=np.array([h,0]);dy=np.array([0,h])
        xp,xm=surface.evaluate(xy+dx),surface.evaluate(xy-dx)
        yp,ym=surface.evaluate(xy+dy),surface.evaluate(xy-dy)
        np.testing.assert_allclose(values["zx"],(xp["z"]-xm["z"])/(2*h),atol=2e-8)
        np.testing.assert_allclose(values["zy"],(yp["z"]-ym["z"])/(2*h),atol=2e-8)
        np.testing.assert_allclose(values["zxx"],(xp["zx"]-xm["zx"])/(2*h),atol=3e-8)
        np.testing.assert_allclose(values["zxy"],(yp["zx"]-ym["zx"])/(2*h),atol=3e-8)

    def test_unperturbed_radial_sphere(self):
        surface=SphericalRBF([[0,0,1]],[0.],.3,.6,1.,50.,.4)
        result=surface.evaluate([[0,0],[.1,.2],[-.2,.3]])
        np.testing.assert_allclose(np.linalg.norm(result["points"],axis=1),50,atol=1e-13)
        np.testing.assert_allclose(result["normal"],result["incident"],atol=1e-14)
        hit=trace_surface(result["points"],result["normal"],result["incident"],plane_origin=(0,0,150))
        np.testing.assert_allclose(hit["outgoing"],result["incident"],atol=1e-14)


class DetectorConservation(unittest.TestCase):
    @staticmethod
    def target(uv):
        mask=(abs(uv[:,0])<=1)&(abs(uv[:,1])<=1)
        return mask.astype(float),mask

    def test_uniform_disk_source_closes_without_global_renormalization(self):
        for edge in (3, 5, 21, 201):
            uv, tri, power = square_disk_mesh(edge)
            self.assertTrue(np.all(power > 0))
            self.assertAlmostEqual(float(power.sum()), 1., places=14)
            vertices = uv[tri]
            a, b = vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0]
            area = (a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/2
            # Every cell with no circular edge carries its physical planar flux.
            rim_vertices = np.isclose(np.linalg.norm(vertices, axis=2), 1., rtol=0, atol=1e-13)
            interior = rim_vertices.sum(axis=1) < 2
            np.testing.assert_allclose(power[interior], area[interior]/np.pi, rtol=2e-14)
            self.assertAlmostEqual(float(np.sum(power-area/np.pi)),
                                   1-float(area.sum())/np.pi, places=14)

    def test_uniform_disk_identity_has_no_central_bright_spot(self):
        def disk_target(uv):
            inside = np.sum(uv*uv, axis=1) <= 1
            return inside.astype(float), inside
        # Center pixels resolve the source cells; no averaging can hide a peak.
        uv, tri, power = square_disk_mesh(21)
        result = conservative_pixels(uv, tri, power, disk_target, np.pi,
                                     Detector((-1.01, 1.01, -1.01, 1.01), 202, 1))
        x=(result['xedges'][:-1]+result['xedges'][1:])/2
        xx, yy=np.meshgrid(x, x)
        central=xx*xx+yy*yy < 0.05**2
        np.testing.assert_allclose(result['delivered'][central], 1., atol=2e-14)

    def test_uniform_map_exact_power_and_native_pixels(self):
        uv,tri,power=square_mesh(9)
        det=Detector((-1,1,-1,1),20,3)
        result=conservative_pixels(uv,tri,power,self.target,4,det)
        np.testing.assert_allclose(result["delivered"],1,atol=1e-14)
        self.assertLess(result["primary_metrics"]["nrmse"],1e-14)
        self.assertAlmostEqual(result["energy"]["detector_power"],1,places=13)

    def test_fold_is_rejected(self):
        uv,tri,power=square_mesh(5)
        uv[:,0]*=-1
        with self.assertRaises(FoldError):
            conservative_pixels(uv,tri,power,self.target,4,Detector((-1,1,-1,1),8))

    def test_detector_truncation_cannot_masquerade_as_zero_spill(self):
        uv,tri,power=square_mesh(5)
        uv += 10
        with self.assertRaises(DetectorExtentError):
            conservative_pixels(uv,tri,power,self.target,4,Detector((-1,1,-1,1),8))

    def test_partial_source_mesh_cannot_be_renormalized(self):
        uv,tri,power=square_mesh(5)
        with self.assertRaisesRegex(ValueError,"partial source"):
            conservative_pixels(uv,tri,power*.5,self.target,4,Detector((-1,1,-1,1),8))

    def test_sobol_zero_pixels_and_lost_power_are_not_hidden(self):
        uv=np.array([[-.5,-.5],[-.5,-.5],[np.nan,np.nan],[5,5.]])
        valid=np.array([True,True,False,True])
        r=sobol_pixels(uv,valid,self.target,4,Detector((-1,1,-1,1),2,1))
        self.assertEqual(r["primary_metrics"]["evaluated_pixel_count"],4)
        self.assertAlmostEqual(r["energy"]["detector_power"],.5)
        self.assertAlmostEqual(r["energy"]["invalid_power"],.25)
        self.assertAlmostEqual(r["energy"]["outside_target_power"],.25)
        self.assertEqual(np.count_nonzero(r["delivered"]==0),3)

    def test_midpoint_outside_energy_for_partial_pixels(self):
        uv,tri,power=square_mesh(5)
        def left_target(q):
            inside=(q[:,0]<0)&(abs(q[:,1])<=1)
            return 2*inside.astype(float),inside
        r=conservative_pixels(uv,tri,power,left_target,4,Detector((-1,1,-1,1),5,4))
        self.assertAlmostEqual(r["energy"]["outside_target_power"],.5,places=13)
        self.assertAlmostEqual(r["energy"]["inside_target_power"],.5,places=13)

    def test_matlab_percentile_convention(self):
        q=np.array([[1.,2.,3.,4.]])
        m=metrics(q,np.ones_like(q),np.ones_like(q,bool))
        self.assertEqual(m["q_pv"],3.)
        self.assertEqual(m["q_robust_pv"],3.)
