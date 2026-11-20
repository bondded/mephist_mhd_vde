import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from vde.campaign import (DIAGNOSTICS, UnphasedWindows, default_policy, freeze_policy,
    inventory, run_campaign, sha256, validate_review, visible_export)
from vde.multishot import Configuration, analyze_frames, summarize_sensitivity
from vde.preprocessing import ROI


class CampaignTests(unittest.TestCase):
    def test_selected_shots_keep_individual_inventory_and_manifest(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); review=root/'reviews.json'; review.write_text('[]')
            rows=pd.DataFrame([dict(shot=s,video_count=0,nxs_count=1,nxs_readable=True,
                visible_emission_available=True,mirnov_available=False,video_available=False,
                mirnov_channel_count=0,mirnov_channels='[]') for s in (1,2)])
            diagnostics=pd.DataFrame({'shot':[1,2],'diagnostic':['visible','visible']})
            with patch('vde.campaign.inventory',return_value=(rows,diagnostics)):
                result=run_campaign(root,root/'output',review,shots=[2])
            self.assertEqual(result.shot.tolist(),[2])
            self.assertEqual(pd.read_csv(root/'output/campaign_inventory.csv').shot.tolist(),[2])
            self.assertEqual(pd.read_csv(root/'output/diagnostic_availability.csv').shot.tolist(),[2])
            self.assertEqual(json.loads((root/'output/run_manifest.json').read_text())['selected_shots'],[2])

    def test_unknown_shot_is_not_substituted(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); review=root/'reviews.json'; review.write_text('[]')
            with patch('vde.campaign.inventory',return_value=(pd.DataFrame({'shot':[1]}),pd.DataFrame())):
                with self.assertRaisesRegex(ValueError,'not found'):
                    run_campaign(root,root/'output',review,shots=[999])

    def test_inventory_union_missing_corrupt_and_ambiguous(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'101.webm').write_bytes(b'video')
            (root/'102MD.nxs').write_bytes(b'corrupt')
            with h5py.File(root/'101MD.nxs', 'w') as f:
                for group in ('spectroscopy/visible_emission', 'magnetic_probes/MP1'):
                    f.create_dataset(group+'/time', data=[0., 1.])
                    f.create_dataset(group+'/data', data=[0., 1.])
            (root/'duplicate').mkdir()
            (root/'duplicate/101.webm').write_bytes(b'other')
            inv, diagnostics = inventory(root)
            rows = inv.set_index('shot')
            self.assertEqual(rows.loc[101, 'video_count'], 2)
            self.assertFalse(rows.loc[101, 'video_available'])
            self.assertTrue(rows.loc[101, 'visible_emission_available'])
            self.assertEqual(rows.loc[101, 'mirnov_channel_count'], 1)
            self.assertFalse(rows.loc[102, 'nxs_readable'])
            self.assertEqual(len(diagnostics), 2*len(DIAGNOSTICS))

    def test_unknown_terminal_is_not_inferred_and_all_frames_remain(self):
        frames = np.zeros((5, 4, 4, 3), dtype=np.uint8)
        frames[1, 1, 1] = 30
        frames[2, 2, 2] = 60
        result = analyze_frames(frames, UnphasedWindows((0,), (3, 4)),
                                Configuration(ROI(0, 0, 4, 4)))
        methods = {name: result for name in ('main', 'S1', 'S2', 'S3')}
        _, metrics = summarize_sensitivity(methods)
        self.assertTrue((metrics.loc[metrics.scope == 'terminal', 'n'] == 0).all())
        self.assertTrue(metrics.terminal_main_net_change_px.isna().all())
        exported = visible_export(result.observables, False)
        self.assertEqual(len(exported), 5)
        self.assertEqual(exported.centroid_valid.sum(), 2)
        self.assertTrue(exported.terminal_window.isna().all())
        self.assertIn('y_c_px', exported)
        self.assertIn('z_opt_px', exported)

    def test_public_diagnostic_names(self):
        df = pd.DataFrame({'halpha_at_center_V': [1], 'halpha_mean_0p1ms_V': [2],
                           'halpha_curve_normalized': [0], 'terminal_window': [True]})
        exported = visible_export(df, True)
        self.assertFalse(any('halpha' in key for key in exported))
        self.assertEqual(exported.visible_emission_mean_0p1ms_V.iloc[0], 2)
        self.assertTrue(exported.terminal_window.iloc[0])

    def test_policy_cannot_be_silently_retuned(self):
        with TemporaryDirectory() as tmp:
            freeze_policy(tmp)
            path = Path(tmp)/'campaign_policy.json'
            policy = json.loads(path.read_text(encoding='utf-8'))
            policy['frame_interval_ms'] = .2
            path.write_text(json.dumps(policy), encoding='utf-8')
            with self.assertRaises(ValueError):
                freeze_policy(tmp)

    def test_review_bound_to_video_evidence_and_approved_interval(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root/'100.webm'; video.write_bytes(b'original')
            evidence = root/'evidence.png'; evidence.write_bytes(b'review')
            record = dict(shot=100, video_sha256=sha256(video), n_frames=6,
                          annotations_confirmed=True, background_confirmed=True,
                          frame_interval_ms=.1, initial=[0], final=[3, 4, 5])
            for name in ('annotation', 'background'):
                record[name+'_evidence'] = str(evidence)
                record[name+'_evidence_sha256'] = sha256(evidence)
            frames = np.zeros((6, 4, 4, 3), dtype=np.uint8)
            self.assertIsInstance(validate_review(record, video, frames, default_policy()), UnphasedWindows)
            record['terminal'] = [2]
            with self.assertRaises(ValueError):
                validate_review(record, video, frames, default_policy())
            record.pop('terminal'); record['frame_interval_ms'] = .2
            with self.assertRaises(ValueError):
                validate_review(record, video, frames, default_policy())
            record['frame_interval_ms'] = .1; evidence.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                validate_review(record, video, frames, default_policy())

    def test_failure_in_one_shot_does_not_abort_campaign(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = root/'reviews.json'; review.write_text('[]')
            rows = pd.DataFrame([
                dict(shot=1, video_count=1, nxs_count=1, nxs_readable=True,
                     visible_emission_available=True, mirnov_available=False),
                dict(shot=2, video_count=0, nxs_count=1, nxs_readable=True,
                     visible_emission_available=True, mirnov_available=True)])
            rows['video_available']=rows.video_count==1
            rows['mirnov_channel_count']=rows.mirnov_available.astype(int)
            rows['mirnov_channels']='[]'
            with patch('vde.campaign.inventory', return_value=(rows, pd.DataFrame())):
                summary = run_campaign(root, root/'output', review)
            self.assertEqual(summary.shot.tolist(), [1, 2])
            self.assertIn('missing_temporal_background_review', summary.reason.iloc[0])
            self.assertIn('missing_video', summary.reason.iloc[1])
            self.assertTrue((root/'output/not_evaluable.csv').is_file())


if __name__ == '__main__':
    unittest.main()
