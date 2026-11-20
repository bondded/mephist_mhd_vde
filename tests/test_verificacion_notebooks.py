from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.ejecutar_verificacion_notebooks import canonical, compare_array, compare_csv


class ComparacionTests(unittest.TestCase):
    def test_dimensiones_de_figura_no_se_confunden_con_direcciones(self):
        self.assertEqual(canonical('<Figure size 1650x780 with 2 Axes>'), '<Figure size 1650x780 with 2 Axes>')

    def test_csv_distingue_cambio_numerico_de_redondeo(self):
        with tempfile.TemporaryDirectory() as directory:
            a,b=Path(directory)/'a.csv',Path(directory)/'b.csv'
            pd.DataFrame({'p':[.025]}).to_csv(a,index=False)
            pd.DataFrame({'p':[.025]}).to_csv(b,index=False)
            self.assertEqual(compare_csv(a,b)['estado'],'IDENTICO')
            pd.DataFrame({'p':[.025+1e-13]}).to_csv(b,index=False)
            self.assertEqual(compare_csv(a,b)['estado'],'EQUIVALENTE')
            pd.DataFrame({'p':[.05]}).to_csv(b,index=False)
            self.assertEqual(compare_csv(a,b)['estado'],'DIFERENTE')

    def test_array_no_admite_tolerancia_ni_cambios_de_nan(self):
        with tempfile.TemporaryDirectory() as directory:
            a,b=Path(directory)/'a.npy',Path(directory)/'b.npy'
            np.save(a,[1.,np.nan]);np.save(b,[1.,np.nan])
            self.assertEqual(compare_array(a,b)['estado'],'IDENTICO')
            np.save(b,[1.+1e-13,np.nan])
            self.assertEqual(compare_array(a,b)['estado'],'DIFERENTE')
