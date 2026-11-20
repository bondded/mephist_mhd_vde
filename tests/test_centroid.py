"""Synthetic moments with known answers; run with unittest discovery."""

import unittest

import numpy as np

from vde.centroid import image_moments, vertical_profile, saturated_fraction, residual_validity, optical_vertical, DetectionCriterion
from vde.preprocessing import ROI


class CentroidTests(unittest.TestCase):
    def test_configurable_integrated_light_detection(self):
        light=np.array([1.,2.,3.,6.,0.])
        default,_=residual_validity(light,[0,4])
        scaled,stats=residual_validity(light,[0,4],criterion=DetectionCriterion(scale=3))
        fixed,_=residual_validity(light,[0,4],criterion=DetectionCriterion('fixed',threshold=2))
        np.testing.assert_array_equal(default,[False,True,True,True,False])
        np.testing.assert_array_equal(scaled,[False,False,False,True,False])
        np.testing.assert_array_equal(fixed,[False,False,True,True,False])
        self.assertEqual(stats['maximum'],1)
        self.assertEqual(stats['threshold'],3)
        for kwargs in ({'method':'bad'},{'scale':0},{'scale':np.nan},
                       {'method':'fixed'},{'method':'fixed','threshold':-1},
                       {'method':'fixed','threshold':1,'scale':2},{'threshold':1}):
            with self.assertRaises(ValueError):DetectionCriterion(**kwargs)

    def test_optical_vertical_uses_original_height_and_preserves_spread(self):
        y = np.array([36., 100., 1239., np.nan])
        np.testing.assert_allclose(optical_vertical(y, 1280), [1243.,1179.,40.,np.nan], equal_nan=True)
        weights = np.array([1.,3.])
        positions = np.array([36.,38.])
        mean_y = np.average(positions,weights=weights)
        z = optical_vertical(positions,1280)
        mean_z = np.average(z,weights=weights)
        self.assertEqual(mean_z, optical_vertical(mean_y,1280))
        self.assertAlmostEqual(np.average((positions-mean_y)**2,weights=weights),
                               np.average((z-mean_z)**2,weights=weights))
        for bad in (0, -1, 12.5, True):
            with self.assertRaises(ValueError): optical_vertical(y,bad)

    def test_single_pixel_absolute_coordinates(self):
        image = np.zeros((4, 5))
        image[1, 3] = 7
        result = image_moments(image, ROI(10, 36, 15, 40))
        self.assertEqual(result, dict(L=7., x_c_px=13., y_c_px=37., sigma_y_px=0.))
        np.testing.assert_array_equal(vertical_profile(image), [0, 7, 0, 0])

    def test_two_weighted_sources_and_scaling(self):
        image = np.array([[1., 0, 0], [0, 0, 0], [0, 0, 3]])
        roi = ROI(20, 100, 23, 103)
        a = image_moments(image, roi)
        b = image_moments(10*image, roi)
        self.assertEqual(a['L'], 4)
        self.assertAlmostEqual(a['x_c_px'], 21.5)
        self.assertAlmostEqual(a['y_c_px'], 101.5)
        self.assertAlmostEqual(a['sigma_y_px'], np.sqrt(.75))
        for key in ('x_c_px', 'y_c_px', 'sigma_y_px'):
            self.assertAlmostEqual(a[key], b[key])
        self.assertEqual(b['L'], 10*a['L'])

    def test_uniform_rectangle(self):
        a = image_moments(np.ones((4, 6)), ROI(7, 36, 13, 40))
        self.assertEqual(a['L'], 24)
        self.assertEqual(a['x_c_px'], 9.5)
        self.assertEqual(a['y_c_px'], 37.5)
        self.assertAlmostEqual(a['sigma_y_px'], np.sqrt(1.25))

    def test_zero_and_bad_inputs(self):
        a = image_moments(np.zeros((2, 3)), ROI(0, 36, 3, 38))
        self.assertEqual(a['L'], 0)
        self.assertTrue(all(np.isnan(a[k]) for k in ('x_c_px','y_c_px','sigma_y_px')))
        for bad in (-np.ones((2,3)), np.full((2,3), np.nan)):
            with self.assertRaises(ValueError): image_moments(bad, ROI(0,36,3,38))
        with self.assertRaises(ValueError): image_moments(np.ones((2,3)), ROI(0,36,2,38))

    def test_rgb_saturation_and_validity_preserve_inputs(self):
        rgb = np.array([[[255, 0, 255], [0, 255, 255]]],dtype=np.uint8)
        np.testing.assert_array_equal(saturated_fraction(rgb), [.5,.5,1])
        light = np.array([0.,2.,1.,100.,3.])
        original = light.copy()
        valid, stats = residual_validity(light, [0,1,2])
        np.testing.assert_array_equal(valid,[False,False,False,True,True])
        np.testing.assert_array_equal(light,original)
        self.assertEqual(stats['threshold'], 2)


if __name__ == '__main__':
    unittest.main()
