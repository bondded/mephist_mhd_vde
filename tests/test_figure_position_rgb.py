import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vde.figure_position_rgb import integrated_rgb,plot_position_rgb
from vde.multishot import Configuration,Windows,analyze_frames
from vde.preprocessing import ROI
from vde.synchronization import ReferenceSignal


class PositionRGBFigureTests(unittest.TestCase):
    def frames(self):
        frames=np.zeros((5,4,4,3),dtype=np.uint8)
        frames[1,1,1]=[30,60,90]
        frames[2,2,2]=[60,120,180]
        frames[3,3,3]=[90,180,240]
        return frames

    def test_rgb_integrals_preserve_channels_and_source(self):
        frames=self.frames();original=frames.copy()
        rgb=integrated_rgb(frames,ROI(0,0,4,4),(0,4))
        np.testing.assert_array_equal(rgb.L_R,[0,30,60,90,0])
        np.testing.assert_array_equal(rgb.L_G,[0,60,120,180,0])
        np.testing.assert_array_equal(rgb.L_B,[0,90,180,240,0])
        np.testing.assert_array_equal(frames,original)

    def test_two_shared_panels_global_normalization_and_labels(self):
        frames=self.frames();roi=ROI(0,0,4,4)
        result=analyze_frames(frames,Windows((0,),(4,),(2,3)),Configuration(roi))
        df=result.observables.assign(t_exp_ms=.2+np.arange(5)*.1,
                                     halpha_mean_0p1ms_V=[.1,1,2,1,.1])
        original=df.copy(deep=True)
        t=np.linspace(0,2,2001)
        reference=ReferenceSignal(t,.2+np.exp(-((t-.4)/.15)**2),{})
        rgb=integrated_rgb(frames,roi,(4,))
        fig,curves,raw=plot_position_rgb(result,df,reference,{'t0_ms':.2,'pearson_r':.9},rgb)
        self.assertEqual(len(fig.axes),2)
        top,bottom=fig.axes
        self.assertTrue(top.get_shared_x_axes().joined(top,bottom))
        self.assertEqual(fig._suptitle.get_text(),'')
        self.assertEqual(top.get_title(),'Centro óptico sobre el fondo de emisión')
        self.assertEqual(bottom.get_title(),'')
        self.assertEqual(bottom.get_xlabel(),'t (ms)')
        self.assertEqual(len(bottom.get_legend().get_texts()),6)
        for ax in [top,bottom,*top.child_axes]:
            self.assertNotIn('[',ax.get_ylabel())
        for column in [c for c in curves if c.endswith('_normalized')]:
            self.assertEqual(curves[column].min(),0)
            self.assertEqual(curves[column].max(),1)
        self.assertEqual(raw.visible_emission_normalized.min(),0)
        self.assertEqual(raw.visible_emission_normalized.max(),1)
        pd.testing.assert_frame_equal(df,original)
        fig.canvas.draw()
        plt.close(fig)

    def test_reject_bad_rgb_input(self):
        with self.assertRaises(ValueError):
            integrated_rgb(np.zeros((5,4,4)),ROI(0,0,4,4),(0,))


if __name__=='__main__':unittest.main()
