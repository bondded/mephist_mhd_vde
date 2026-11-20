import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vde.synchronization import (FRAME_INTERVAL_MS,ReferenceSignal,ReferenceAverager,
    fit_offset,load_halpha,synchronize_optical,plot_synchronized,normalize_curve)
from vde.multishot import Result


class SynchronizationTests(unittest.TestCase):
    def reference(self):
        t=np.arange(0,10.001,.001)
        h=.2+2*np.exp(-((t-3.4)/.37)**2)+.8*np.exp(-((t-4.5)/.63)**2)
        return ReferenceSignal(t,h,{})

    def test_known_offset_fixed_spacing_and_gain_invariance(self):
        ref=self.reference();true_offset=1.25
        centers=true_offset+np.arange(51)*FRAME_INTERVAL_MS
        light=ReferenceAverager(ref).sample(centers)*137+10
        metric,scan,matched,ln,hn=fit_offset(light,ref)
        self.assertAlmostEqual(metric['t0_ms'],true_offset,places=9)
        self.assertEqual(metric['frame_interval_ms'],.1)
        self.assertFalse(metric['frame_interval_fitted'])
        self.assertAlmostEqual(metric['pearson_r'],1,places=12)
        self.assertLess(metric['normalized_rmse'],1e-10)
        np.testing.assert_allclose(ln,hn,atol=1e-10)
        other=fit_offset(light*3,ref)[0]
        self.assertEqual(other['t0_ms'],metric['t0_ms'])

    def test_centered_average_linear_signal_and_no_extrapolation(self):
        t=np.linspace(0,2,2001)
        average=ReferenceAverager(ReferenceSignal(t,2*t+3,{}))
        centers=np.array([.2,.7,1.8])
        np.testing.assert_allclose(average.sample(centers),2*centers+3,atol=1e-10)
        for bad in ([0],[2],[np.nan]):
            with self.assertRaises(ValueError):average.sample(bad)

    def test_reject_degenerate_and_unsupported_alignment(self):
        ref=self.reference()
        with self.assertRaises(ValueError):fit_offset(np.ones(51),ref)
        with self.assertRaises(ValueError):fit_offset(np.arange(51),ReferenceSignal(ref.time_ms,np.ones_like(ref.time_ms),{}))
        with self.assertRaises(ValueError):fit_offset(np.arange(51),ref,search_bounds_ms=(-1,1))
        with self.assertRaises(ValueError):fit_offset(np.arange(51),ref,offset_step_ms=0)
        with self.assertRaises(ValueError):normalize_curve([1,1])
        with self.assertRaises(ValueError):ReferenceSignal([0,0,1],[1,2,3],{})

    def test_legacy_reader_and_path_restoration(self):
        from scripts import procesamiento_senales as ps
        before=ps.ruta
        with TemporaryDirectory() as folder:
            path=Path(folder)/'123MD.nxs'
            with h5py.File(path,'w') as f:
                g=f.create_group('spectroscopy/visible_emission')
                g.create_dataset('time',data=np.linspace(0,1,11)).attrs['units']='ms'
                g.create_dataset('data',data=np.linspace(-1,1,11)).attrs['units']='V'
            signal=load_halpha(123,folder)
            np.testing.assert_allclose(signal.signal_v,np.abs(np.linspace(-1,1,11)))
            self.assertEqual(ps.ruta,before)
            self.assertEqual(signal.metadata['time_units'],'ms')
            with patch.object(ps,'get_emission',side_effect=RuntimeError('fixture')):
                with self.assertRaises(RuntimeError):load_halpha(123,folder)
            self.assertEqual(ps.ruta,before)

    def test_all_original_observables_and_three_shared_axes(self):
        ref=self.reference();t0=1.25
        light=ReferenceAverager(ref).sample(t0+np.arange(51)*.1)
        df=pd.DataFrame(dict(frame_index=np.arange(51),L=light,
            x_c_px=np.full(51,2.),y_c_px=np.full(51,2.),z_opt_px=np.full(51,7.),
            sigma_y_px=np.full(51,.5),centroid_valid=np.arange(51)%2==0))
        original=df.copy()
        optical=Result(df,np.tile(light[:,None],(1,4)),None,
            dict(image_height=10,configuration={'roi':dict(x0=0,y0=1,x1=4,y1=5)},
                 residual={'threshold':.3},windows={'terminal':[25,26,27]}))
        synced,metrics,_,_=synchronize_optical(optical,ref)
        pd.testing.assert_frame_equal(synced[original.columns],original)
        pd.testing.assert_frame_equal(optical.observables,original)
        np.testing.assert_allclose(synced.t_exp_ms,t0+original.frame_index*.1,atol=1e-10)
        self.assertEqual(len(synced),51)
        fig=plot_synchronized(optical,synced,ref,metrics,shot=123)
        self.assertEqual(len(fig.axes),3)
        for ax in fig.axes[1:]:
            self.assertTrue(fig.axes[0].get_shared_x_axes().joined(fig.axes[0],ax))
        fig.canvas.draw()
        for ax in fig.axes[1:]:
            np.testing.assert_allclose(fig.axes[0].get_position().bounds[::2],ax.get_position().bounds[::2])
        plt.close(fig)
