"""Pruebas de carga y sobrescritura sin ejecutar cÃ¡lculos cientÃ­ficos."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import nbformat
import pandas as pd
from scripts import ejecutar_campana_mirnov as c


class CsvCampaign(unittest.TestCase):
    def test_external_csv_and_duplicate_validation(self):
        with tempfile.TemporaryDirectory(dir=c.ROOT/'tests') as directory:
            path = Path(directory)/'nuevo.csv'
            frame = pd.read_csv(c.PARAMETERS)
            frame.loc[frame.shot == 4242, ['frecuencia_modo_Hz','lowcut_Hz','highcut_Hz']] = [26000,24000,28000]
            frame.to_csv(path,index=False)
            with patch.object(c,'PARAMETERS',path):
                config = c.load_config(4242)
                self.assertEqual(config['frecuencia_modo_Hz'],26000)
                nb,_ = c.prepare_definitive_notebook(4242)
                self.assertIn(repr(str(path.resolve())), nb.cells[1].source)
                self.assertNotIn('aprobacion_parametros.json', str(nb))
                fp = c.definitive_fingerprint(4242)
                self.assertEqual(fp['csv_sha256'],c.sha(path))
            pd.concat([frame,frame.iloc[:1]]).to_csv(path,index=False)
            with self.assertRaises(ValueError):
                c.load_config(4242,path)

    def test_overwrite_cleans_stale_results_and_executes_ab(self):
        with tempfile.TemporaryDirectory(dir=c.ROOT/'tests') as directory:
            base = Path(directory)
            definitive = base/'definitiva'
            output = definitive/'4242'
            output.mkdir(parents=True)
            (output/'ejecucion.json').write_text('{}')
            (output/'obsoleto.csv').write_text('viejo')
            notebooks = base/'notebooks'
            notebooks.mkdir()
            path = notebooks/'analisis_4242.ipynb'
            path.write_text('viejo')
            nb = nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_code_cell('pass',metadata={'indice_referencia':i})
                for i in (0,2,4,6)])
            def prepare(*args):
                output.mkdir(exist_ok=True)
                return nb,output
            pd.DataFrame(columns=['shot','fase']).to_csv(base/'registro_procesamiento.csv',index=False)
            with patch.multiple(c,BASE=base,DEFINITIVE=definitive,NOTEBOOKS=notebooks),                     patch.object(c,'prepare_definitive_notebook',side_effect=prepare), patch.object(c,'definitive_fingerprint',return_value={}),                     patch.object(c.NotebookClient,'execute') as execute:
                result = c.execute_definitive(4242)
                executed = execute.call_args  # no kernel or scientific calculation
            self.assertEqual(result['estado'],'completado_C_E4')
            self.assertFalse((output/'obsoleto.csv').exists())
            self.assertEqual(len(nbformat.read(path,as_version=4).cells),4)
            self.assertTrue((output/'ejecucion.json').exists())
