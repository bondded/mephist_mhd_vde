"""Puertas de aprobación y preservación de las copias, sin ejecutar ciencia."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import ejecutar_campana_mirnov as c


class DefinitiveApproval(unittest.TestCase):
    def test_seleccion_y_limites_congelados(self):
        excluded = {4250,4257,4258,4259,4260,4261,4264}
        frame = pd.read_csv(c.PARAMETERS)
        self.assertEqual(set(frame.loc[~frame.aprobado,'shot']),excluded)
        for shot in frame.loc[frame.aprobado,'shot']:
            row = c.approved_config(int(shot))
            self.assertAlmostEqual(row['frecuencia_modo_Hz']-row['lowcut_Hz'],2000)
            self.assertAlmostEqual(row['highcut_Hz']-row['frecuencia_modo_Hz'],2000)
            self.assertEqual(row['t_inicio_ms'],7.5)
            self.assertEqual(row['t_final_ms'],row['t_pico2_usuario_ms'])
        for shot in excluded:
            with self.assertRaises(PermissionError): c.approved_config(shot)

    def test_parametro_alterado_rechazado(self):
        frame = pd.read_csv(c.PARAMETERS)
        frame.loc[frame.shot==4242,'lowcut_Hz'] += 1
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temp:
            p = Path(temp)/'parametros.csv'; frame.to_csv(p,index=False)
            with patch.object(c,'PARAMETERS',p):
                self.assertAlmostEqual(c.approved_config(4242)['lowcut_Hz'], frame.loc[frame.shot==4242,'lowcut_Hz'].iloc[0])

    def test_sin_aprobacion_bloqueado(self):
        with patch.object(c,'APPROVAL',ROOT/'tests/no_existe_aprobacion.json'):
            self.assertEqual(c.approved_config(4241)['shot_vacio'],4261)

    def test_copias_preservan_AB_y_aislan_exportacion(self):
        for shot in [4241,4242,4248]:
            original = nbformat.read(c.NOTEBOOKS/f'analisis_{shot}.ipynb',as_version=4)
            new, output = c.prepare_definitive_notebook(shot)
            for index in [2,4]:
                b = next(x for x in new.cells if x.metadata.get('indice_referencia')==index)
                self.assertIsNone(b.execution_count)
                self.assertFalse(b.outputs)
            export = next(x.source for x in new.cells if x.metadata.get('indice_referencia')==33)
            self.assertNotIn('ruta_maestro',export)
            self.assertTrue(output.is_relative_to(c.DEFINITIVE))
            text = '\n'.join(x.source for x in new.cells)
            for literal in ['10_000','default_rng(4241)','b=1999','seed=20261114','n_sim=500','seed=20261115']:
                self.assertIn(literal,text)

    def test_piloto_historico_separado(self):
        new, output = c.prepare_definitive_notebook(4241,historical=True)
        self.assertEqual(output.name,'piloto_historico_4241')
        self.assertEqual(c.HISTORICAL_CONFIG['frecuencia_modo_Hz'],25080)


    def test_guardado_atomico_reintenta_sin_truncar(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temp:
            target=Path(temp)/'notebook.ipynb'
            target.write_text('contenido anterior',encoding='utf8')
            nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('Nuevo')])
            original_replace=c.os.replace
            attempts=[]
            def transient(source,dest):
                attempts.append(1)
                if len(attempts)==1:
                    self.assertEqual(target.read_text(encoding='utf8'),'contenido anterior')
                    raise OSError(22,'bloqueo simulado')
                return original_replace(source,dest)
            with patch.object(c.os,'replace',side_effect=transient),patch.object(c.time,'sleep'):
                c.write_notebook_atomic(nb,target)
            self.assertEqual(len(attempts),2)
            self.assertEqual(nbformat.read(target,as_version=4).cells[0].source,'Nuevo')
            self.assertEqual(list(Path(temp).glob('*.tmp')),[])

    def test_reanudacion_rechaza_ciencia_alterada(self):
        fingerprint=c.definitive_fingerprint(4241)
        nb,_=c.prepare_definitive_notebook(4241)
        cell=next(x for x in nb.cells if x.metadata.get('indice_referencia')==10)
        cell.source=cell.source.replace('10_000','100')
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as temp:
            path=Path(temp)/'copia.ipynb';nbformat.write(nb,path)
            self.assertFalse(c.compatible_orchestration_resume(4241,{'fingerprint':fingerprint},fingerprint,path))


if __name__ == '__main__': unittest.main()
