import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vde.multishot import Configuration, Windows, analyze_frames
from vde.preprocessing import ROI
from vde.position_intensity import generate_from_video, plot_position_intensity, _indices, _horizontal_axis
from vde.centroid import DetectionCriterion


class PositionIntensityTests(unittest.TestCase):
    def setUp(self):
        self.frames=np.zeros((5,5,5,3),dtype=np.uint8)
        for k in (1,2,3): self.frames[k,k,k]=60
        self.windows=Windows((0,),(4,),(1,2,3))
        self.config=Configuration(ROI(0,1,5,5))

    def test_coordinates_and_lower_intensity_panel(self):
        result=analyze_frames(self.frames,self.windows,self.config)
        fig=plot_position_intensity(self.frames,result,2)
        self.assertEqual(len(fig.axes),2)
        top,bottom=fig.axes
        self.assertTrue(top.get_shared_x_axes().joined(top,bottom))
        fig.canvas.draw()
        np.testing.assert_allclose(top.get_position().bounds[::2],bottom.get_position().bounds[::2])
        mesh=top.collections[0].get_coordinates()
        np.testing.assert_allclose(mesh[0,0],[-.5,3.5])
        np.testing.assert_allclose(mesh[-1,-1],[4.5,-.5])
        np.testing.assert_allclose(bottom.lines[0].get_ydata(),result.observables.L/1e6)
        self.assertEqual(bottom.get_subplotspec().rowspan.start,1)
        plt.close(fig)

    def test_video_entry_point_exports_all_observables(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);video=root/'synthetic.webm';video.write_bytes(b'fixture')
            with patch('vde.position_intensity.read_frames',return_value=self.frames):
                paths=generate_from_video(video,root/'out',self.windows,2,self.config)
            df=pd.read_csv(paths['csv'])
            self.assertEqual(len(df),5)
            np.testing.assert_allclose(df.z_opt_px,4-df.y_c_px,equal_nan=True)
            self.assertTrue(df.sigma_y_px.dropna().eq(0).all())
            self.assertEqual(df.centroid_valid.tolist(),[False,True,True,True,False])
            self.assertNotIn('experimental_time_s',df)
            self.assertTrue(paths['figure'].is_file())
            self.assertEqual(json.loads(paths['metadata'].read_text(encoding='utf-8'))['selected_frame'],2)

    def test_bounds_and_inclusive_cli_windows(self):
        self.assertEqual(_indices('30:50'),tuple(range(30,51)))
        self.assertEqual(_indices('0,2,30:32'),(0,2,30,31,32))
        for bad in ('0,0','3:1','-1','0:2,2:3',''):
            with self.assertRaises(argparse.ArgumentTypeError): _indices(bad)
        result=analyze_frames(self.frames,self.windows,self.config)
        with self.assertRaises(ValueError):plot_position_intensity(self.frames,result,5)

    def test_detection_only_changes_flags_not_moments(self):
        main=analyze_frames(self.frames,self.windows,self.config)
        alt=analyze_frames(self.frames,self.windows,self.config,
                           detection=DetectionCriterion(method='fixed',threshold=100))
        for column in ('L','x_c_px','y_c_px','z_opt_px','sigma_y_px'):
            np.testing.assert_allclose(main.observables[column],alt.observables[column],equal_nan=True)
        self.assertFalse(alt.observables.centroid_valid.any())
        self.assertTrue(alt.observables.L_validity_threshold.eq(100).all())

    def test_future_nonuniform_times_are_supplied_not_synchronized(self):
        times=np.array([0,.002,.005,.006,.010])
        result=analyze_frames(self.frames,self.windows,self.config)
        fig=plot_position_intensity(self.frames,result,experimental_times_s=times)
        top,bottom=fig.axes
        np.testing.assert_array_equal(top.lines[0].get_xdata(),times)
        np.testing.assert_array_equal(bottom.lines[0].get_xdata(),times)
        np.testing.assert_allclose(top.collections[0].get_coordinates()[0,:,0],[-.001,.001,.0035,.0055,.008,.012])
        plt.close(fig)
        with TemporaryDirectory() as folder:
            root=Path(folder);video=root/'synthetic.webm';video.write_bytes(b'fixture')
            # Large offsets must not destroy sub-millisecond time increments in CSV.
            precise=1e9+np.array([0,.00001,.00003,.00006,.0001])
            with patch('vde.position_intensity.read_frames',return_value=self.frames):
                paths=generate_from_video(video,root/'out',self.windows,config=self.config,
                                           experimental_times_s=precise)
            exported=pd.read_csv(paths['csv'],float_precision='round_trip')
            np.testing.assert_array_equal(exported.experimental_time_s,precise)
            np.testing.assert_array_equal(exported.frame_index,np.arange(5))
            meta=json.loads(paths['metadata'].read_text(encoding='utf-8'))
            self.assertFalse(meta['horizontal_axis']['synchronization_performed'])
            self.assertEqual(meta['horizontal_axis']['source'],'supplied_by_caller')

    def test_reject_bad_future_time_vectors(self):
        for bad in ([0,1],[0,1,2,3,3],[0,2,1,3,4],[0,1,2,3,np.nan],[[0,1,2,3,4]],
                    np.arange(5).astype('datetime64[s]'),[True]*5,['0','1','2','3','4']):
            with self.assertRaises(ValueError):_horizontal_axis(5,bad)
