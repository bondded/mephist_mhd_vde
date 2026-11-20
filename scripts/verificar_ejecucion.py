"""Comprueba instalación, entradas y reanudación sin ejecutar análisis científicos."""
from pathlib import Path
import argparse
import ast
from collections import Counter
import importlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import av
import h5py
import nbformat
import pandas as pd
from IPython.core.inputtransformer2 import TransformerManager
from nbclient import NotebookClient

from scripts import ejecutar_campana_mirnov as mirnov
from scripts.trazabilidad import compatible_fingerprints, digest, matches_historical
from vde.campaign import default_policy
from vde.campaign_validation import verify_original_results


def verify(*, kernel=False, only_kernel=False):
    checks = []

    def check(name, action):
        print(f'Comprobando: {name}', flush=True)
        try:
            detail = action()
            checks.append(dict(comprobacion=name, estado='OK', detalle=detail))
        except Exception as exc:
            checks.append(dict(comprobacion=name, estado='ERROR', detalle=f'{type(exc).__name__}: {exc}'))

    def imports():
        names = ['numpy', 'scipy', 'pandas', 'matplotlib', 'h5py', 'av', 'PIL',
                 'nbformat', 'nbclient', 'ipykernel', 'jupyter_client',
                 'scripts.mirnov', 'scripts.procesamiento_senales',
                 'validacion.mc02_correlacion.monte_carlo_auditado',
                 'validacion.e2_coherencia.E_coherencia_4241',
                 'validacion.e2_coherencia.F1_control_instrumental_4241']
        names += ['vde.' + p.stem for p in (ROOT / 'vde').glob('*.py') if p.stem != '__init__']
        for name in names:
            importlib.import_module(name)
        return dict(importaciones=len(names), python=sys.version.split()[0], interprete=sys.executable)

    def notebooks():
        transformer = TransformerManager()
        paths = list((ROOT / 'notebooks').rglob('*.ipynb'))
        paths += list((ROOT / 'validacion').rglob('*.ipynb'))
        paths.append(ROOT / 'resultados/mirnov/definitiva/piloto_historico_4241.ipynb')
        cells = 0
        for path in paths:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            for cell in notebook.cells:
                if cell.cell_type == 'code':
                    compile(transformer.transform_cell(cell.source), str(path), 'exec')
                    cells += 1
        for folder in ('scripts', 'vde', 'validacion'):
            for path in (ROOT / folder).rglob('*.py'):
                ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        return dict(notebooks=len(paths), celdas_compiladas=cells)

    def mirnov_inputs():
        inventory = pd.read_csv(mirnov.BASE / 'inventario_descargas.csv')
        parameters = pd.read_csv(mirnov.PARAMETERS)
        for row in inventory.to_dict('records'):
            path = ROOT / row['ruta_datos']
            if digest(path) != row['sha256']:
                raise AssertionError(f"Cambió el NXS de {row['shot']}")
            with h5py.File(path, 'r'):
                pass
        selected = parameters.loc[parameters.aprobado, 'shot'].astype(int).tolist()
        for shot in selected:
            mirnov.approved_config(shot)
        preserved = mirnov.verify_preservation()
        return dict(nxs=len(inventory), aprobadas=len(selected), referencias_preservadas=preserved)

    def mirnov_resume():
        selected = pd.read_csv(mirnov.PARAMETERS)
        selected = selected.loc[selected.aprobado, 'shot'].astype(int).tolist()
        states = Counter()
        for shot, historical in [(4241, True)] + [(shot, False) for shot in selected]:
            output = mirnov.DEFINITIVE / ('piloto_historico_4241' if historical else str(shot))
            manifest = json.loads((output / 'ejecucion.json').read_text(encoding='utf-8'))
            fingerprint = mirnov.definitive_fingerprint(shot, historical)
            if not compatible_fingerprints(manifest['fingerprint'], fingerprint):
                raise AssertionError(f'{shot}: fingerprint incompatible')
            for path, expected in manifest['archivos'].items():
                if not matches_historical(ROOT / path, expected):
                    raise AssertionError(f'{shot}: artefacto alterado: {path}')
            notebook = output.with_suffix('.ipynb') if historical else mirnov.NOTEBOOKS / f'analisis_{shot}.ipynb'
            if historical:
                notebook = mirnov.DEFINITIVE / 'piloto_historico_4241.ipynb'
            if not mirnov.compatible_orchestration_resume(shot, manifest, fingerprint, notebook, historical):
                raise AssertionError(f'{shot}: celdas científicas distintas de la plantilla configurada')
            state = manifest['estado']
            if shot == 4248 and not historical:
                assert state == 'revision_manual' and 'tres segmentos' in manifest['error']
            else:
                assert state == 'completado_C_E4', (shot, state)
            states[state] += 1
        return dict(estados_incluido_piloto_historico=dict(states), kernels_iniciados=0,
                    parcial_previsto='4248: E1–E4 requieren una decisión científica; C/MC02 conservados')

    def vde_inputs():
        base = ROOT / 'resultados/vde/campaign'
        policy = json.loads((base / 'campaign_policy.json').read_text(encoding='utf-8'))
        assert policy == default_policy(), 'Cambió la política científica'
        reviews = json.loads((base / 'reviews_approved.json').read_text(encoding='utf-8'))
        evidence_count = video_count = 0
        missing_videos = []
        for record in reviews:
            video = ROOT / 'datos/videos' / f"{record['shot']}.webm"
            for name in ('annotation', 'background'):
                field = name + '_evidence'
                if field in record:
                    path = ROOT / record[field]
                    assert digest(path) == record[name + '_evidence_sha256'], path
                    evidence_count += 1
            if not video.is_file():
                missing_videos.append(record['shot'])
                continue
            assert digest(video) == record['video_sha256'], video
            # Only decode: no optical preprocessing, centroids or synchronization.
            with av.open(str(video)) as container:
                count = sum(1 for _ in container.decode(video=0))
            assert count == record['n_frames'], (video, count)
            video_count += 1
        summary = pd.read_csv(base / 'campaign_summary.csv')
        assert all(summary.set_index('shot').loc[shot, 'status'] == 'not_evaluable' for shot in missing_videos)
        return dict(videos_decodificados=video_count, evidencias=evidence_count,
                    videos_ausentes_ya_documentados=missing_videos,
                    estados=summary.status.value_counts().to_dict())

    def vde_regression():
        base = ROOT / 'resultados/vde'
        checks = verify_original_results(base / 'campaign', base / 'multishot',
            base / 'synchronization', base / 'sensitivity/sensitivity_summary.csv', write_report=False)
        return dict(comparaciones_exactas=len(checks), reprocesamiento_optico=False)

    def kernel_smoke():
        cells = ['import sys\nprint("INTERPRETE_OK")',
                 'import numpy, scipy, pandas, matplotlib\nprint("PAQUETES_OK")',
                 'from scripts import mirnov\nfrom vde import campaign\nprint("MODULOS_OK")',
                 'assert sys.executable == ' + repr(sys.executable) + '\nprint("KERNEL_OK")']
        notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(cell) for cell in cells])
        client = NotebookClient(notebook, timeout=120, startup_timeout=60, kernel_name='mephist_mhd_vde',
                                resources={'metadata': {'path': str(ROOT)}})
        client.on_cell_executed = lambda cell, cell_index, **kwargs: print(
            f'Kernel: celda de comprobación {cell_index + 1}/4 terminada', flush=True)
        client.execute()
        return 'Kernel mephist_mhd_vde iniciado e importaciones correctas; sin lecturas experimentales.'

    if not only_kernel:
        check('Dependencias e importaciones', imports)
        check('Scripts y notebooks', notebooks)
        check('Entradas y aprobación Mirnov', mirnov_inputs)
        check('Reanudación de toda la campaña Mirnov', mirnov_resume)
        check('Entradas, evidencias y vídeos VDE', vde_inputs)
        check('Referencias numéricas VDE', vde_regression)
    if kernel:
        check('Kernel Jupyter', kernel_smoke)
    return dict(resultado='OK' if all(c['estado'] == 'OK' for c in checks) else 'ERROR',
                comprobaciones=checks, analisis_experimentales_ejecutados=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', action='store_true', help='Inicia un kernel sólo para comprobar imports')
    parser.add_argument('--solo-kernel', action='store_true', help='Comprueba únicamente el arranque y los imports del kernel')
    parser.add_argument('--informe', type=Path, default=ROOT / 'docs/estado_ejecucion.json')
    args = parser.parse_args()
    report = verify(kernel=args.kernel or args.solo_kernel, only_kernel=args.solo_kernel)
    args.informe.parent.mkdir(parents=True, exist_ok=True)
    args.informe.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for item in report['comprobaciones']:
        print(f"{item['estado']}: {item['comprobacion']}", flush=True)
        if item['estado'] != 'OK':
            print(item['detalle'], flush=True)
    raise SystemExit(report['resultado'] != 'OK')
