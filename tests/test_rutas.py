"""Comprobaciones de ubicación; no ejecutan análisis experimentales."""
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import nbformat
import numpy as np
import pandas as pd

from scripts import ejecutar_campana_mirnov, mirnov, procesamiento_senales
from vde import campaign, synchronization

ROOT = Path(__file__).resolve().parents[1]


class RutasTests(unittest.TestCase):
    def test_tablas_ab_encuentran_csv_en_figuras_al_ejecutar_todo(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder); figures=base/'figuras'; figures.mkdir()
            parameters=base/'parametros.csv'
            pd.DataFrame([dict(shot=4241,busqueda_min_kHz=20,busqueda_max_kHz=30)]).to_csv(parameters,index=False)
            for coil in ejecutar_campana_mirnov.COILS:
                pd.DataFrame(dict(frecuencia_kHz=[10.,20.,25.,30.,40.],
                                  amplitud_V=[0.,1.,2.,1.,0.])).to_csv(figures/f'B_{coil}_espectro.csv',index=False)
            with patch.object(ejecutar_campana_mirnov,'PARAMETERS',parameters):
                table=ejecutar_campana_mirnov.descriptive_tables(4241,base)
                self.assertEqual(len(table),4)
                self.assertTrue((table.frecuencia_kHz==25).all())
    def test_mirnov_exploratoria_no_recalcula_manifiesto_incompatible(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            output = base / 'exploracion/4241'
            output.mkdir(parents=True)
            notebooks = base / 'notebooks'
            notebooks.mkdir()
            notebook = notebooks / 'analisis_4241.ipynb'
            notebook.write_text('registro conservado', encoding='utf-8')
            (output / 'ejecucion.json').write_text('{"estado":"completado_A_B"}', encoding='utf-8')
            with patch.object(ejecutar_campana_mirnov, 'EXP', base / 'exploracion'), \
                 patch.object(ejecutar_campana_mirnov, 'NOTEBOOKS', notebooks), \
                 patch.object(ejecutar_campana_mirnov, 'execution_fingerprint', return_value={}), \
                 patch.object(ejecutar_campana_mirnov.NotebookClient, 'execute') as execute:
                with self.assertRaisesRegex(RuntimeError, 'Se conserva sin recalcular'):
                    ejecutar_campana_mirnov.execute_exploration(4241)
                execute.assert_not_called()
            self.assertEqual(notebook.read_text(encoding='utf-8'), 'registro conservado')

    def test_lectores_y_plantilla_desde_otra_carpeta(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                self.assertEqual(Path(procesamiento_senales.ruta), ROOT / 'datos/shots')
                self.assertEqual(mirnov.RUTA_NXS, ROOT / 'datos/shots')
                self.assertTrue(ejecutar_campana_mirnov.TEMPLATE.is_file())
                self.assertTrue(ejecutar_campana_mirnov.NOTEBOOKS.is_dir())
            finally:
                os.chdir(previous)

    def test_notebooks_encuentran_raiz_desde_su_carpeta(self):
        previous = Path.cwd()
        try:
            notebooks = list((ROOT / 'notebooks').rglob('*.ipynb'))
            notebooks += list((ROOT / 'validacion').rglob('*.ipynb'))
            for path in notebooks:
                with self.subTest(notebook=path.relative_to(ROOT)):
                    notebook = nbformat.read(path, as_version=4)
                    source = next(c.source for c in notebook.cells if c.cell_type == 'code')
                    # Sólo ejecutar la preparación de rutas, antes de las celdas originales.
                    bootstrap = source.split('os.chdir(ROOT)', 1)[0] + 'os.chdir(ROOT)\n'
                    os.chdir(path.parent)
                    scope = {}
                    exec(bootstrap, scope)
                    self.assertEqual(scope['ROOT'], ROOT)
                    self.assertEqual(Path.cwd(), ROOT)
        finally:
            os.chdir(previous)

    def test_sincronizacion_admite_videos_separados_de_nxs(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            videos, shots = base / 'videos', base / 'shots'
            videos.mkdir()
            shots.mkdir()
            video = videos / '4241.webm'
            video.write_bytes(b'only a path fixture')
            digest = hashlib.sha256(video.read_bytes()).hexdigest()
            cached = SimpleNamespace(observables=pd.DataFrame({'k': [0]}),
                                     metadata={'video_sha256': digest})
            evidence = dict(shot=4241, confirmed=True, frame_interval_ms=.1,
                            checked_frame_count=1, video_sha256=digest)
            for name in ('observables.csv', 'vertical_profiles.csv', 'metadata.json'):
                (base / name).write_bytes(b'cache path fixture')
            with patch.object(synchronization, 'load_cached_optical', return_value=cached), \
                 patch.object(synchronization, 'load_halpha',
                              side_effect=RuntimeError('stop before analysis')) as reader:
                with self.assertRaisesRegex(RuntimeError, 'stop before analysis'):
                    synchronization.run_synchronization(
                        4241, base, shots, base / 'output', evidence, video_directory=videos)
                reader.assert_called_once_with(4241, shots)

    def test_evidencias_historicas_se_resuelven_en_el_consolidado(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            evidence = base / 'resultados/vde/campaign/review/100/annotations.png'
            evidence.parent.mkdir(parents=True)
            evidence.write_bytes(b'review fixture')
            video = base / '100.webm'
            video.write_bytes(b'video fixture')
            record = dict(shot=100, video_sha256=campaign.sha256(video), n_frames=6,
                          annotations_confirmed=True, background_confirmed=True,
                          frame_interval_ms=.1, initial=[0], final=[3, 4, 5])
            for name in ('annotation', 'background'):
                record[name + '_evidence'] = str(
                    base / 'original/results/vde/campaign/review/100/annotations.png')
                record[name + '_evidence_sha256'] = campaign.sha256(evidence)
            with patch.object(campaign, '_REPO_ROOT', base):
                windows = campaign.validate_review(
                    record, video, np.zeros((6, 4, 4, 3), dtype=np.uint8),
                    campaign.default_policy())
            self.assertEqual(windows.final, (3, 4, 5))
