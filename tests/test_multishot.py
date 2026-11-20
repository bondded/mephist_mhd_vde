import unittest
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from vde.preprocessing import ROI
from vde.multishot import Windows, Configuration, CONFIGURATIONS, analyze_frames, sensitivity, load_observables, summarize_sensitivity


class MultishotTests(unittest.TestCase):
    def test_only_one_parameter_changes(self):
        self.assertEqual(replace(CONFIGURATIONS['S1'],intensity='mean'),CONFIGURATIONS['main'])
        self.assertEqual(replace(CONFIGURATIONS['S2'],roi=CONFIGURATIONS['main'].roi),CONFIGURATIONS['main'])
        self.assertEqual(replace(CONFIGURATIONS['S3'],background='final'),CONFIGURATIONS['main'])

    def test_detection_intersection_and_terminal_metrics(self):
        frames=np.zeros((5,4,4,3),dtype=np.uint8)
        frames[1,1,1]=30; frames[2,2,2]=60; frames[3,3,3]=90
        windows=Windows((0,),(4,),(2,3))
        config=Configuration(ROI(0,1,4,4))
        main=analyze_frames(frames,windows,config)
        diff,stats=sensitivity(main,main)
        self.assertEqual(main.observables.centroid_valid.tolist(),[False,True,True,True,False])
        self.assertEqual(main.observables.loc[1,'y_c_px'],1)
        self.assertEqual(main.observables.loc[1,'z_opt_px'],2)
        self.assertEqual(main.metadata['image_height'],4)
        self.assertTrue(np.isnan(main.observables.loc[0,'z_opt_px']))
        terminal=stats[(stats.scope=='terminal') & (stats.coordinate=='y_c_px')].iloc[0]
        self.assertEqual(terminal.n,2)
        self.assertEqual(terminal.MAE,0)
        self.assertEqual(terminal.main_net_change_px,1)
        self.assertTrue(terminal.direction_preserved)
        terminal_z=stats[(stats.scope=='terminal') & (stats.coordinate=='z_opt_px')].iloc[0]
        self.assertEqual(terminal_z.main_net_change_px,-terminal.main_net_change_px)
        alternative=analyze_frames(frames,windows,config)
        alternative.observables.loc[1,'centroid_valid']=False
        alternative.observables['y_c_px']+=2
        _,stats=sensitivity(main,alternative)
        all_y=stats[(stats.scope=='all') & (stats.coordinate=='y_c_px')].iloc[0]
        self.assertEqual(all_y.n,2)
        self.assertEqual(all_y.MAE,2)
        self.assertEqual(all_y.RMSE,2)
        self.assertEqual(all_y.max_abs,2)
        self.assertEqual(all_y.mean_bias,2)

    def test_bias_sign_common_endpoints_and_cache(self):
        frames=np.zeros((5,4,4,3),dtype=np.uint8)
        for k in (1,2,3): frames[k,k,k]=60
        main=analyze_frames(frames,Windows((0,),(4,),(1,2,3)),Configuration(ROI(0,0,4,4)))
        alt=analyze_frames(frames,Windows((0,),(4,),(1,2,3)),Configuration(ROI(0,0,4,4)))
        alt.observables.loc[1,'centroid_valid']=False
        alt.observables['z_opt_px']-=.25
        _,stats=sensitivity(main,alt)
        row=stats[(stats.scope=='terminal') & (stats.coordinate=='z_opt_px')].iloc[0]
        self.assertEqual(row.mean_bias,-.25)
        self.assertEqual(row.MAE,.25)
        self.assertEqual(row.start_index,2)
        self.assertEqual(row.end_index,3)
        self.assertEqual(row.n,2)
        self.assertEqual(row.main_net_change_px,-1)
        self.assertEqual(row.alternative_net_change_px,-1)
        self.assertTrue(row.direction_preserved)
        with TemporaryDirectory() as folder:
            folder=Path(folder)
            main.observables.to_csv(folder/'observables.csv',index=False)
            (folder/'metadata.json').write_text(json.dumps(main.metadata),encoding='utf-8')
            loaded=load_observables(folder)
            np.testing.assert_allclose(loaded.observables.z_opt_px,main.observables.z_opt_px,equal_nan=True)
            self.assertIsNone(loaded.profiles)
        alt.observables['terminal_window']=False
        with self.assertRaises(ValueError): sensitivity(main,alt)

    def test_empty_comparison_and_window_validation(self):
        frames=np.zeros((3,2,2,3),dtype=np.uint8)
        windows=Windows((0,),(2,),(1,))
        result=analyze_frames(frames,windows,Configuration(ROI(0,0,2,2)))
        _,stats=sensitivity(result,result)
        self.assertTrue(stats.MAE.isna().all())
        self.assertTrue((stats.n==0).all())
        with self.assertRaises(ValueError): Windows((0,),(2,),(2,)).validate(3)

    def test_terminal_endpoints_shared_across_all_configurations(self):
        frames=np.zeros((6,5,5,3),dtype=np.uint8)
        for k in (1,2,3,4): frames[k,k,k]=60
        windows=Windows((0,),(5,),(1,2,3,4))
        methods={name:analyze_frames(frames,windows,Configuration(ROI(0,0,5,5)))
                 for name in ('main','S1','S2')}
        methods['S1'].observables.loc[1,'centroid_valid']=False
        methods['S2'].observables.loc[4,'centroid_valid']=False
        _,summary=summarize_sensitivity(methods)
        self.assertTrue(summary.terminal_start_index.eq(2).all())
        self.assertTrue(summary.terminal_end_index.eq(3).all())
        self.assertTrue(summary.terminal_main_net_change_px.eq(-1).all())
        self.assertTrue(summary.terminal_direction_preserved.all())
        self.assertTrue(summary.loc[summary.scope=='terminal','n'].eq(3).all())
