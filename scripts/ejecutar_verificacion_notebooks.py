"""Ejecuta copias aisladas y compara salidas; jamás ejecuta notebooks originales."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'resultados/verificacion_notebooks'
WORK = RUN / 'workspace'
MIRNOV_SOURCE = ROOT.parent / 'mephist-mirnov-validation'
VDE_SOURCE = ROOT.parent / 'mephist-vde-analysis'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def key(path):
    return str(path).replace('\\', '/').replace('/', '__').removesuffix('.ipynb')


def canonical(value):
    text = str(value)
    for path in (WORK, ROOT, MIRNOV_SOURCE, VDE_SOURCE):
        for spelling in (str(path), path.as_posix()):
            text = text.replace(spelling, '<REPO>')
            text = text.replace(spelling.replace('\\', '\\\\'), '<REPO>')
    text = re.sub(r'(?i)datos[\\/]+(?:datos_4_descargas|shots|videos)[\\/]+([^\s\"\'<>]+)',
                  lambda m: 'datos/' + ('videos/' if '.webm' in m[1] else 'shots/') + m[1], text)
    text = re.sub(r'datos[\\/]+datos_4_descargas(?![\\/])', 'datos/shots', text)
    text = re.sub(r'results[\\/]+vde', 'resultados/vde', text)
    text = re.sub(r'notebooks[\\/]+campana', 'notebooks/mirnov/campana', text)
    text = re.sub(r'(?:(?:resultados[\\/]+validacion|<VALIDACION>)[\\/]+)?(E_coherencia_4241_resultados|F1_control_instrumental_4241_resultados|MC02_aplicacion_4241)(?=[\\/\s\"\'<>]|$)([\\/]*)',
                  lambda m: '<VALIDACION>/' + m[1] + ('/' if m[2] else ''), text)
    text = re.sub(r'(?:<REPO>|<VALIDACION>|datos|resultados|notebooks)[\\/]+[^\s\"\'<>]+',
                  lambda m: re.sub(r'[\\/]+', '/', m[0]), text)
    text = re.sub(r'\b[0-9a-f]{64}\b', '<SHA256>', text)
    text = re.sub(r'\b0x[0-9a-fA-F]+\b', '<DIRECCION>', text)
    text = re.sub(r'ipykernel_\d+', 'ipykernel_<PID>', text)
    return text.replace('\r\n', '\n')


def compare_csv(expected, actual):
    import numpy as np
    import pandas as pd
    a, b = pd.read_csv(expected, float_precision='round_trip'), pd.read_csv(actual, float_precision='round_trip')
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        common = [name for name in a if name in b]
        identical = False
        if len(a) == len(b) and common:
            lhs, rhs = a[common].copy(), b[common].copy()
            for name in common:
                if not pd.api.types.is_numeric_dtype(lhs[name]):
                    lhs[name] = lhs[name].fillna('<NA>').map(canonical)
                    rhs[name] = rhs[name].fillna('<NA>').map(canonical)
            try:
                pd.testing.assert_frame_equal(lhs, rhs, check_exact=True, check_dtype=False)
                identical = True
            except AssertionError:
                pass
        return dict(estado='DIFERENTE', motivo='Columnas o dimensiones diferentes', original=list(a.shape), nuevo=list(b.shape),
                    columnas_agregadas=[name for name in b if name not in a],
                    columnas_faltantes=[name for name in a if name not in b],
                    columnas_comunes_identicas=identical, numero_columnas_comunes=len(common))
    different = []
    approximate = []
    for name in a:
        if pd.api.types.is_numeric_dtype(a[name]) and pd.api.types.is_numeric_dtype(b[name]):
            x, y = a[name].to_numpy(), b[name].to_numpy()
            if np.array_equal(x, y, equal_nan=True):
                continue
            if np.allclose(x, y, rtol=1e-12, atol=1e-12, equal_nan=True):
                approximate.append(name)
            else:
                finite = np.isfinite(x) & np.isfinite(y)
                different.append(dict(columna=name, max_diferencia_absoluta=float(np.max(np.abs(x[finite]-y[finite]))) if finite.any() else None))
        else:
            x = a[name].fillna('<NA>').map(canonical)
            y = b[name].fillna('<NA>').map(canonical)
            if not x.equals(y):
                different.append(dict(columna=name, motivo='Contenido textual o valores ausentes diferentes'))
    return dict(estado='DIFERENTE' if different else 'EQUIVALENTE' if approximate else 'IDENTICO',
                filas=len(a), columnas=len(a.columns), diferencias=different,
                columnas_con_redondeo=approximate)


def compare_array(expected, actual):
    import numpy as np
    a, b = np.load(expected, allow_pickle=False), np.load(actual, allow_pickle=False)
    try:
        aa = {name: a[name] for name in a.files} if hasattr(a, 'files') else {'array': a}
        bb = {name: b[name] for name in b.files} if hasattr(b, 'files') else {'array': b}
        if set(aa) != set(bb):
            return dict(estado='DIFERENTE', motivo='Claves de arrays diferentes')
        changed = []
        for name, x in aa.items():
            y = bb[name]
            equal = x.shape == y.shape and (np.array_equal(x, y, equal_nan=True)
                    if np.issubdtype(x.dtype, np.number) else np.array_equal(x, y))
            if not equal:
                changed.append(name)
        return dict(estado='DIFERENTE' if changed else 'IDENTICO', arrays=len(aa), diferencias=changed)
    finally:
        if hasattr(a, 'close'): a.close()
        if hasattr(b, 'close'): b.close()


def compare_png(expected, actual):
    import numpy as np
    from PIL import Image
    with Image.open(expected) as x, Image.open(actual) as y:
        a, b = np.asarray(x.convert('RGBA')), np.asarray(y.convert('RGBA'))
    if a.shape != b.shape:
        return dict(estado='RENDER_DISTINTO', dimensiones_original=list(a.shape), dimensiones_nuevas=list(b.shape))
    different = int(np.count_nonzero(np.any(a != b, axis=-1)))
    return dict(estado='IDENTICO' if different == 0 else 'RENDER_DISTINTO', pixeles_diferentes=different)


def compare_notebook(expected, actual):
    import base64
    from io import BytesIO
    import numpy as np
    from PIL import Image
    a = json.loads(expected.read_text(encoding='utf-8'))
    b = json.loads(actual.read_text(encoding='utf-8'))
    cells = []
    for index, (old, new) in enumerate(zip(a['cells'], b['cells'])):
        if new['cell_type'] != 'code': continue
        def texts(cell):
            values = []
            for output in cell.get('outputs', []):
                if output['output_type'] == 'stream':
                    values.append(''.join(output.get('text', [])))
                elif output['output_type'] == 'error':
                    values.append(output.get('ename', '') + ': ' + output.get('evalue', ''))
                else:
                    values.append(''.join(output.get('data', {}).get('text/plain', [])))
            return canonical(''.join(values))
        x, y = texts(old), texts(new)
        images = []
        old_sizes, new_sizes = [], []
        old_images = [o['data']['image/png'] for o in old.get('outputs', []) if 'image/png' in o.get('data', {})]
        new_images = [o['data']['image/png'] for o in new.get('outputs', []) if 'image/png' in o.get('data', {})]
        for lhs, rhs in zip(old_images, new_images):
            with Image.open(BytesIO(base64.b64decode(lhs))) as im: ia = np.asarray(im.convert('RGBA'))
            with Image.open(BytesIO(base64.b64decode(rhs))) as im: ib = np.asarray(im.convert('RGBA'))
            old_sizes.append([int(ia.shape[1]), int(ia.shape[0])])
            new_sizes.append([int(ib.shape[1]), int(ib.shape[0])])
            images.append(ia.shape == ib.shape and np.array_equal(ia, ib))
        cells.append(dict(celda=index, ejecutada=new.get('execution_count') is not None,
            texto_igual_normalizando_rutas_y_metadatos=x == y,
            imagenes_originales=len(old_images), imagenes_nuevas=len(new_images),
            imagenes_identicas=sum(images),
            dimensiones_originales=old_sizes, dimensiones_nuevas=new_sizes,
            muestra_original=x[:700] if x != y else '', muestra_nueva=y[:700] if x != y else ''))
    return cells


def baseline_for(output):
    relative = output.relative_to(WORK)
    baseline = ROOT / relative
    if not baseline.is_file() and '/definitiva/' in relative.as_posix():
        shot = relative.parts[3]
        if shot == 'piloto_historico_4241':
            shot = '4241'
        candidate = ROOT/'resultados/mirnov/exploracion'/shot/output.name
        if candidate.is_file():
            baseline = candidate
    if not baseline.is_file() and 'mc02_correlacion' in relative.parts:
        baseline = MIRNOV_SOURCE/output.name
    if not baseline.is_file() and output.name == '4241_panel_optico_editable.png':
        embedded = RUN/'panel_vde_original.png'
        if embedded.is_file():
            baseline = embedded  # PNG extraído sin cambios de la salida original de la celda 7.
    return baseline


def scopes(relative):
    path = Path(relative)
    if path.parent.name == 'campana':
        shot = path.stem.split('_')[-1]
        phase = 'exploracion' if shot in ('4250', '4264') else 'definitiva'
        return [Path(f'resultados/mirnov/{phase}/{shot}')]
    return {
        'analisis_referencia.ipynb': [Path('resultados/mirnov/4241'), Path('resultados/mirnov/resumen_campana_mirnov.csv')],
        'analisis_estadistico.ipynb': [Path('resultados/mirnov/estadistica')],
        'piloto_historico_4241.ipynb': [Path('resultados/mirnov/definitiva/piloto_historico_4241')],
        'VDE_04_multishot.ipynb': [Path('resultados/vde/multishot')],
        'VDE_05_sensibilidad.ipynb': [Path('resultados/vde/sensitivity')],
        'VDE_06_sincronizacion.ipynb': [Path('resultados/vde/synchronization')],
        'VDE_07_panel_optico_editable.ipynb': [Path('resultados/vde/presentation')],
        'coherencia_espectral.ipynb': [Path('resultados/validacion/E_coherencia_4241_resultados'), Path('resultados/validacion/F1_control_instrumental_4241_resultados')],
        'validacion_monte_carlo-4.ipynb': [Path('resultados/validacion/mc02_correlacion'), Path('resultados/validacion/MC02_aplicacion_4241')],
    }[path.name]


def worker(relative):
    import nbformat
    from nbclient import NotebookClient
    job_key = key(relative)
    status_path = RUN / 'progreso' / (job_key + '.json')
    path = WORK / relative
    notebook = nbformat.read(path, as_version=4)
    original = ROOT / relative
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.execution_count = None
            cell.outputs = []
    start = time.time()
    status = dict(notebook=relative, estado='EJECUTANDO', celda=None, inicio_utc_epoch=start)
    write_json(status_path, status)
    client = NotebookClient(notebook, timeout=7200, startup_timeout=120,
        kernel_name='mephist_mhd_vde', resources={'metadata': {'path': str(path.parent)}}, allow_errors=False)
    def save(cell, cell_index, **kwargs):
        status.update(celda=cell_index, segundos=time.time()-start)
        write_json(status_path, status)
        nbformat.write(notebook, path)
        print(f'{relative}: celda {cell_index}', flush=True)
    client.on_cell_executed = save
    error = None
    try:
        client.execute()
    except Exception as exc:
        error = dict(tipo=type(exc).__name__, mensaje=str(exc))
    finally:
        nbformat.write(notebook, path)
    stop = next((dict(celda=i, tipo=o.get('ename'), mensaje=o.get('evalue'))
        for i,c in enumerate(notebook.cells) for o in c.get('outputs', []) if o['output_type']=='error'), None)
    expected_stop = bool(stop and (
        Path(relative).name == 'analisis_4248.ipynb' and 'tres segmentos' in stop['mensaje']
        or Path(relative).name in ('analisis_4250.ipynb','analisis_4264.ipynb')
        and stop['tipo']=='PermissionError' and 'Fase 2 bloqueada' in stop['mensaje']))
    status.update(estado='PARADA_PREVISTA' if expected_stop else 'ERROR' if error else 'COMPLETADO',
                  segundos=time.time()-start, error=error, parada=stop,
                  celdas_ejecutadas=sum(c.get('execution_count') is not None for c in notebook.cells if c.cell_type=='code'))
    artifacts = []
    for scope in scopes(relative):
        target = WORK / scope
        files = [target] if target.is_file() else list(target.rglob('*'))
        for output in files:
            if not output.is_file() or output.suffix not in ('.csv','.npz','.npy','.png'):
                continue
            if output.stat().st_mtime < start - 1:
                continue  # Copied inputs are not counted as regenerated outputs.
            rel = output.relative_to(WORK)
            baseline = baseline_for(output)
            record = dict(archivo=rel.as_posix(), sha256_nuevo=digest(output))
            if not baseline.is_file():
                record.update(estado='SIN_REFERENCIA_ORIGINAL')
            else:
                record['sha256_original'] = digest(baseline)
                try:
                    if output.suffix == '.csv': result = compare_csv(baseline, output)
                    elif output.suffix in ('.npz','.npy'): result = compare_array(baseline, output)
                    else: result = compare_png(baseline, output)
                    record.update(result)
                except Exception as exc:
                    record.update(estado='ERROR_COMPARACION', motivo=f'{type(exc).__name__}: {exc}')
            artifacts.append(record)
    status['artefactos'] = artifacts
    status['salidas_celdas'] = compare_notebook(original, path)
    status['notebook_ejecutado'] = path.relative_to(ROOT).as_posix()
    write_json(RUN / 'comparaciones' / (job_key + '.json'), status)
    write_json(status_path, status)
    print(f'{relative}: {status["estado"]}, {status["segundos"]:.1f} s', flush=True)
    return status


def prepare():
    if WORK.exists():
        return json.loads((RUN/'plan.json').read_text(encoding='utf-8'))
    RUN.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.ipynb_checkpoints')
    for folder in ('scripts','vde','notebooks','validacion','datos'):
        print('Copiando espacio aislado:', folder, flush=True)
        shutil.copytree(ROOT/folder, WORK/folder, ignore=ignore)
    for name in ('pyproject.toml','.python-version','uv.lock'):
        shutil.copy2(ROOT/name, WORK/name)
    for folder in ('mirnov','vde','validacion','estadistica'):
        if (ROOT/'resultados'/folder).exists():
            print('Copiando referencias de resultados:', folder, flush=True)
            shutil.copytree(ROOT/'resultados'/folder, WORK/'resultados'/folder, ignore=ignore)
    relatives = [p.relative_to(ROOT).as_posix() for folder in ('notebooks','validacion')
                 for p in (ROOT/folder).rglob('*.ipynb')]
    relatives.append('resultados/mirnov/definitiva/piloto_historico_4241.ipynb')
    # Originals are referenced for comparison only, never submitted to a kernel.
    protected = set(ROOT/p for p in relatives)
    protected.update((ROOT/'docs').rglob('*.ipynb'))
    for source in (MIRNOV_SOURCE,VDE_SOURCE):
        protected.update(p for p in source.rglob('*.ipynb') if '.venv' not in p.parts and '.git' not in p.parts)
    protected.update(p for folder in ('mirnov','vde','validacion','estadistica')
                     for p in (ROOT/'resultados'/folder).rglob('*') if p.is_file())
    hashes = {str(p):digest(p) for p in sorted(protected)}
    write_json(RUN/'originales_sin_ejecutar.json', hashes)
    plans = []
    for relative in relatives:
        dependencies = []
        name = Path(relative).name
        if name in ('VDE_05_sensibilidad.ipynb','VDE_06_sincronizacion.ipynb'):
            dependencies=['notebooks/vde/VDE_04_multishot.ipynb']
        elif name=='VDE_07_panel_optico_editable.ipynb':
            dependencies=['notebooks/vde/VDE_06_sincronizacion.ipynb']
        elif name=='analisis_estadistico.ipynb':
            dependencies=[p for p in relatives if '/campana/' in p]
        priority=0 if name=='validacion_monte_carlo-4.ipynb' else 1 if name=='coherencia_espectral.ipynb' else 2
        plans.append(dict(notebook=relative,dependencias=dependencies,prioridad=priority))
    plans.sort(key=lambda p:(p['prioridad'],p['notebook']))
    plan=dict(notebooks=plans, rtol_csv=1e-12, atol_csv=1e-12,
        arrays='Igualdad exacta, incluidos NaN; sin tolerancia en NPY/NPZ.',
        comparacion_visual='PNG por dimensiones y píxeles; se informa toda diferencia de render.',
        originales_ejecutados=False, parametros_semillas_iteraciones_modificados=False)
    write_json(RUN/'plan.json', plan)
    return plan


def run(retry_errors=False):
    plan=prepare()
    done={}
    for job in plan['notebooks']:
        saved=RUN/'comparaciones'/(key(job['notebook'])+'.json')
        if saved.exists():
            previous=json.loads(saved.read_text(encoding='utf-8'))
            if retry_errors and previous['estado'] in ('ERROR','ERROR_PROCESO'):
                archive=RUN/'intentos_previos'/key(job['notebook']);archive.mkdir(parents=True,exist_ok=True)
                shutil.copy2(saved,archive/'comparacion.json')
                shutil.copy2(WORK/job['notebook'],archive/'notebook.ipynb')
                log=RUN/'logs'/(key(job['notebook'])+'.txt')
                if log.exists():shutil.copy2(log,archive/'ejecucion.txt')
            else:
                done[job['notebook']]=previous
    pending=[p for p in plan['notebooks'] if p['notebook'] not in done]
    def launch(job):
        relative=job['notebook'];log=RUN/'logs'/(key(relative)+'.txt');log.parent.mkdir(parents=True,exist_ok=True)
        env=os.environ.copy();env['PYTHONUTF8']='1'
        env['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
        env['IPYTHONDIR']=str(RUN/'runtime'/key(relative)/'ipython')
        env['JUPYTER_RUNTIME_DIR']=str(RUN/'runtime'/key(relative)/'jupyter')
        Path(env['IPYTHONDIR']).mkdir(parents=True,exist_ok=True)
        Path(env['JUPYTER_RUNTIME_DIR']).mkdir(parents=True,exist_ok=True)
        env.pop('MPLBACKEND',None)
        with log.open('w',encoding='utf-8') as output:
            process=subprocess.run([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',relative],
                cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        saved=RUN/'comparaciones'/(key(relative)+'.json')
        if saved.exists(): return json.loads(saved.read_text(encoding='utf-8'))
        return dict(notebook=relative,estado='ERROR_PROCESO',returncode=process.returncode,log=log.relative_to(ROOT).as_posix())
    with ThreadPoolExecutor(max_workers=2) as pool:
        running={}
        while pending or running:
            for job in list(pending):
                if len(running)>=2:break
                if not all(dep in done for dep in job['dependencias']):continue
                print('INICIADO:',job['notebook'],flush=True)
                running[pool.submit(launch,job)]=job;pending.remove(job)
            if not running:raise RuntimeError('Dependencias sin resolver')
            completed,_=wait(running,timeout=30,return_when=FIRST_COMPLETED)
            for future in completed:
                job=running.pop(future);result=future.result();done[job['notebook']]=result
                print('TERMINADO:',job['notebook'],result['estado'],flush=True)
            write_json(RUN/'estado.json',dict(completados=len(done),total=len(plan['notebooks']),
                ejecutando=[j['notebook'] for j in running.values()],pendientes=[j['notebook'] for j in pending],
                resultados=done))
    originals=json.loads((RUN/'originales_sin_ejecutar.json').read_text(encoding='utf-8'))
    changed=[p for p,expected in originals.items() if not Path(p).is_file() or digest(p)!=expected]
    final=dict(originales_intactos=not changed,originales_alterados=changed,
        total_notebooks=len(done),resultados=list(done.values()),
        alcance='Ejecución real de copias, kernels limpios, mismas fuentes y parámetros; originales sin ejecutar.',
        plan='resultados/verificacion_notebooks/plan.json')
    write_json(RUN/'informe.json',final)
    print('VERIFICACIÓN FINAL: originales intactos =',not changed,'; notebooks =',len(done),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker')
    parser.add_argument('--retry-errors',action='store_true')
    args=parser.parse_args()
    if args.worker: worker(args.worker)
    else: run(retry_errors=args.retry_errors)
