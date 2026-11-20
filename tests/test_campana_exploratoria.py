"""Pruebas de orquestación; no ejecutan C, MC02, E1–E4 ni F1."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import ejecutar_campana_mirnov as c
import nbformat
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class CampanaExploratoria(unittest.TestCase):
    def test_fingerprint_roundtrip(self):
        for shot in [4241,4242]:
            fp=c.execution_fingerprint(shot)
            self.assertEqual(fp,json.loads(json.dumps(fp)))

    def test_plantilla_y_bloqueo(self):
        template=nbformat.read(c.TEMPLATE,as_version=4)
        for shot in [4241,4242]:
            nb=c.generate_notebook(shot,regression=shot==4241)
            for old in template.cells:
                if old.cell_type=='markdown':
                    self.assertIn(old.source,[cell.source for cell in nb.cells])
            for cell in nb.cells:
                if cell.cell_type=='code':
                    self.assertIsNone(cell.execution_count)
                    self.assertFalse(cell.outputs)
                    if cell.metadata.get('indice_referencia',-1)>=5 and cell.source.strip():
                        self.assertTrue(cell.source.startswith('if not FASE2_AUTORIZADA:'))

    def test_salidas_AB_conservadas(self):
        for shot in [4241,4242]:
            path=c.NOTEBOOKS/f'analisis_{shot}.ipynb'
            nb=nbformat.read(path,as_version=4)
            for index in [2,4]:
                cell=next(x for x in nb.cells if x.metadata.get('indice_referencia')==index)
                self.assertIsNotNone(cell.execution_count)
                self.assertFalse(any(o.output_type=='error' for o in cell.outputs))
                self.assertTrue(any('image/png' in o.get('data',{}) for o in cell.outputs))

    def test_csv_externo_sin_pilotos(self):
        with patch.object(sys,'argv',['campana','--fase','definitiva','--shots','4242',
                '--parametros',str(c.PARAMETERS)]), patch.object(c,'execute_definitive') as execute,                 patch.object(c,'consolidate_definitive'), patch.object(c,'run_definitive_pilots') as pilots:
            c.main()
            execute.assert_called_once_with(4242,force=False)
            pilots.assert_not_called()

    def test_busqueda_grafico_y_segmento_separados(self):
        p=pd.read_csv(c.PARAMETERS).set_index('shot')
        self.assertEqual(p.loc[4241,'busqueda_min_kHz'],20)
        self.assertEqual(p.loc[4241,'busqueda_max_kHz'],30)
        self.assertEqual(p.loc[4241,'grafico_f_min_kHz'],0)
        self.assertEqual(p.loc[4241,'grafico_f_max_kHz'],50)
        self.assertEqual(p.loc[4241,'nperseg_espectrograma'],128)
        self.assertEqual(p.loc[4264,'nperseg_espectrograma'],64)
        self.assertEqual(p.loc[4264,'nperseg'],128)  # Welch definitivo sin cambios.
        self.assertEqual(p.loc[4264,'nperseg_fase'],96)

    def test_escala_acf_conserva_datos(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests',prefix='escala_acf_') as directory:
            fig,axes=plt.subplots(4,3)
            x=np.array([0.,10.,20.,30.,40.]); y=np.array([100.,50.,2.,3.,200.])
            for row in range(4):
                for col in range(3): axes[row,col].plot(x,y)
                axes[row,2].set_xlim(0,50)
            c.record_figure(fig,4241,'A',directory)
            scales=pd.read_csv(Path(directory)/'A_escalas_y_picos.csv')
            self.assertTrue((scales.frecuencia_pico_kHz==30).all())
            np.testing.assert_allclose(scales.limite_y_superior,3.3)
            self.assertTrue((scales.n_bins_sobre_limite_y==3).all())
            for row in range(4):
                np.testing.assert_array_equal(axes[row,2].lines[0].get_ydata(),y)
                self.assertEqual(axes[row,2].get_xlim(),(0.,50.))
            plt.close(fig)

    def test_errores_aislados_sin_calculos(self):
        # Fallos simulados de kernel: se conservan ambos parciales y estados,
        # sin tocar los notebooks reales ni ejecutar funciones científicas.
        with tempfile.TemporaryDirectory(dir=ROOT/'tests',prefix='orquestacion_') as directory:
            base=Path(directory)/'resultados'; base.mkdir()
            params=base/'parametros.csv'
            pd.read_csv(c.PARAMETERS).to_csv(params,index=False)
            pd.read_csv(c.BASE/'inventario_descargas.csv').to_csv(base/'inventario_descargas.csv',index=False)
            with patch.multiple(c,BASE=base,EXP=base/'exploracion',PARAMETERS=params,NOTEBOOKS=Path(directory)/'notebooks'), patch.object(c.NotebookClient,'execute',side_effect=RuntimeError('fallo controlado sin cálculo')):
                for shot in [4241,4242]:
                    result=c.execute_exploration(shot)
                    self.assertEqual(result['estado'],'error_A_B')
                    self.assertIn('fallo controlado',result['error'])
                    self.assertTrue((c.NOTEBOOKS/f'analisis_{shot}.ipynb').exists())
                log=pd.read_csv(base/'registro_procesamiento.csv')
                self.assertEqual(set(log.shot),{4241,4242})
