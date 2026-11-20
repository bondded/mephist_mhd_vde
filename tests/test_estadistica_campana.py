"""Verifica las nuevas tasas ópticas y denominadores sin ejecutar Monte Carlo."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from scripts.estadistica_campana import fit_terminal_growth, significance_counts
from scripts.ejecutar_campana_combinada import build, ROOT


class CampaignStatistics(unittest.TestCase):
    def test_missing_mean_and_video_are_independent_omissions(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temp:
            nb, sections, statuses=build(9999,np.nan,Path(temp))
            self.assertEqual(statuses['mirnov']['estado'],'omitido')
            self.assertEqual(statuses['vde']['estado'],'omitido')
            self.assertIn('PROM EST',statuses['mirnov']['razon'])
            self.assertEqual([stage for stage,_ in sections],['mirnov','vde','corriente'])
            source='\n'.join(c.source for c in nb.cells)
            self.assertNotIn('resultado_MC',source)
            self.assertNotIn('run_campaign(',source)

    def test_exponential_terminal_uses_reviewed_samples_only(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'123'
            optical=folder/'vde/shots/123'
            optical.mkdir(parents=True)
            t=np.arange(8)*.1
            terminal=np.array([False,True,True,True,True,True,False,False])
            z=20*np.exp(.35*t)
            z[~terminal]=9999
            pd.DataFrame(dict(t_exp_ms=t,z_opt_px=z,terminal_window=terminal,
                centroid_valid=np.ones(8,dtype=bool))).to_csv(optical/'observables.csv',index=False)
            result=fit_terminal_growth(folder)
            self.assertEqual(result['gamma_estado'],'evaluado')
            self.assertEqual(result['gamma_n_ajuste'],5)
            self.assertAlmostEqual(result['gamma_ms_inv'],.35,places=10)
            self.assertAlmostEqual(result['gamma_r2_log'],1)
            frame=pd.read_csv(optical/'observables.csv')
            frame['terminal_window']=False
            frame.to_csv(optical/'observables.csv',index=False)
            self.assertEqual(fit_terminal_growth(folder)['gamma_estado'],'no_evaluable')

    def test_omissions_do_not_count_as_negative_tests(self):
        frame=pd.DataFrame(dict(correlacion_significativa=[True,False,True,np.nan],
            coherencia_significativa=[False,False,np.nan,np.nan]))
        counts,joint=significance_counts(frame)
        self.assertEqual(counts.evaluables.tolist(),[3,2])
        self.assertEqual(counts.no_significativas.tolist(),[1,2])
        self.assertEqual(counts.no_evaluables.tolist(),[1,2])
        self.assertEqual(joint.n.sum(),2)
        self.assertTrue((joint.denominador_evaluable==2).all())


if __name__=='__main__':unittest.main()
