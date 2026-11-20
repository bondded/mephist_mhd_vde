"""Orquestación de notebooks Mirnov: exploración y campaña desde CSV.

No contiene filtros, estimadores de correlación/coherencia ni contrastes nuevos.
La plantilla y los módulos científicos se conservan sin modificaciones.
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import shutil
import sys
import time
import uuid

import h5py
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
import numpy as np
import pandas as pd

try:
    from .trazabilidad import matches_historical, compatible_fingerprints
except ImportError:
    from trazabilidad import matches_historical, compatible_fingerprints

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "resultados/mirnov"
EXP = BASE / "exploracion"
NOTEBOOKS = ROOT / "notebooks/mirnov/campana"
TEMPLATE = ROOT / "notebooks/mirnov/analisis_referencia.ipynb"
COILS = ("MP1", "MP4", "MP6", "MP8")
VACUUMS = (4260, 4261)  # Identificados como controles en PLAN_VALIDACION_MIRNOV.
PARAMETERS = BASE / "parametros_campana.csv"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_revision(reference='HEAD'):
    """Metadato opcional: un checkout nuevo puede no tener commits ni tags."""
    try:
        result = subprocess.run(['git', 'rev-parse', reference], cwd=ROOT,
                                text=True, capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def methodology_revision():
    revision = git_revision('v1.0-mirnov^{commit}')
    if revision:
        return revision
    metadata = EXP/'auditoria/entorno.json'
    if metadata.is_file():
        return json.loads(metadata.read_text(encoding='utf8')).get('metodologia_commit')
    return None


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf8")


def write_csv(path, frame):
    """Un único escritor; reemplazo atómico, sin añadir filas duplicadas."""
    path = Path(path)
    frame = frame.copy()
    # Los errores completos siguen en el notebook/manifiesto; el registro CSV
    # usa texto legible, sin secuencias de color ANSI ni espacios de terminal.
    for column in ['error','motivo_revision_exclusion']:
        if column in frame.columns:
            frame[column] = frame[column].map(lambda value:
                '\n'.join(line.rstrip() for line in re.sub(r'\x1b\[[0-9;]*m','',value).splitlines())
                if isinstance(value,str) else value)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def preserved_files():
    files = [TEMPLATE, ROOT / "validacion/e2_coherencia/coherencia_espectral.ipynb",
             ROOT / "scripts/mirnov.py", ROOT / "scripts/procesamiento_senales.py"]
    for folder in ("datos", "resultados/validacion/E_coherencia_4241_resultados", "resultados/validacion/F1_control_instrumental_4241_resultados",
                   "resultados/validacion/MC02_aplicacion_4241", "resultados/mirnov"):
        files.extend(p for p in (ROOT / folder).rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def verify_preservation():
    old = json.loads((EXP / "auditoria/preservacion.json").read_text(encoding="utf8"))
    changed = [p for p, digest in old.items() if not matches_historical(ROOT / p, digest)]
    if changed:
        raise AssertionError(f"Archivos originales alterados: {changed}")
    return len(old)


def settings(file):
    values = {}
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and name.startswith(("PowSync/HV/", "PowSync/LV/", "PowSync/sync")):
            values[name] = float(obj[()])
    file.visititems(visit)
    return values


def inventory():
    """Inventaría originales, adquisición y referencias sin ejecutar C–F1."""
    sys.path.insert(0, str(ROOT))
    from scripts import procesamiento_senales as ps
    files = sorted((ROOT / "datos").rglob("*.nxs"))
    if not files:
        raise FileNotFoundError("No hay NXS en datos")
    if not (EXP / "auditoria/preservacion.json").exists():
        write_json(EXP / "auditoria/preservacion.json", preserved_files())
    drives, rows, channels = {}, [], []
    for path in files:
        shot = int(path.stem[:4])
        row = dict(shot=shot, archivo_disponible=True, ruta_datos=str(path.relative_to(ROOT)),
                   sha256=sha(path), bytes=path.stat().st_size, es_vacio=shot in VACUUMS)
        with h5py.File(path, "r") as f:
            drives[shot] = settings(f)
            row["comentario"] = f["META/Main/Description"][()].decode(errors="replace")
            row["corriente_disponible"] = f.get("rogowski_coils/rog_internal/data") is not None
            ha = np.asarray(f["spectroscopy/visible_emission/data"][:])
            row["emision_disponible"] = bool(ha.size > 1 and np.isfinite(ha).all() and np.std(ha) > 0)
            complete = True
            for coil in COILS:
                group = f.get(f"magnetic_probes/{coil}")
                x = np.asarray(group["data"][:]) if group is not None and "data" in group else np.array([])
                t = np.asarray(group["time"][:], dtype=float) if group is not None and "time" in group else np.array([])
                valid = bool(x.size == t.size and x.size >= 288 and np.isfinite(x).all()
                             and np.isfinite(t).all() and np.all(np.diff(t) > 0) and np.std(x) > 0)
                uniform = valid and np.allclose(np.diff(t), np.median(np.diff(t)), rtol=1e-3, atol=1e-9)
                c = dict(shot=shot,bobina=coil,n_datos=x.size,n_tiempos=t.size,valida=valid,
                         muestreo_uniforme=bool(uniform),fs_Hz=1000/np.median(np.diff(t)) if t.size>1 else np.nan,
                         t_inicio_ms=t[0]+1.93 if t.size else np.nan,
                         t_final_ms=t[-1]+1.93 if t.size else np.nan)
                channels.append(c)
                row[f"{coil}_valida"] = valid
                row[f"{coil}_n"] = x.size
                row[f"{coil}_fs_Hz"] = c["fs_Hz"]
                complete &= valid and uniform
            row["mirnov_completas"] = bool(complete)
        ps.ruta = str(path.parent) + os.sep
        tip, ip = ps.obtener_corriente_plasma(shot)
        row["corriente_lector_valida"] = bool(len(tip)==len(ip) and len(ip)>2 and np.isfinite(ip).all())
        row["Ip_max_contextual_kA"] = float(np.max(ip)-np.min(ip)) if row["corriente_lector_valida"] else np.nan
        row["plasma"] = False if shot in VACUUMS else bool(row["emision_disponible"] or row["corriente_lector_valida"])
        row["evidencia_plasma"] = "control documentado sin plasma" if shot in VACUUMS else (
            "emision disponible; corriente contextual" if row["emision_disponible"] else "corriente contextual; falta emision, revisar")
        row["plasma_inicio_ms"] = row["plasma_final_ms"] = np.nan
        if row["plasma"] and row["emision_disponible"]:
            try:
                start, end = ps.obtener_tiempos_plasma(shot)
                if np.isfinite([start,end]).all() and end>start:
                    row["plasma_inicio_ms"], row["plasma_final_ms"] = float(start), float(end)
            except Exception as exc:
                row["problema_emision"] = str(exc)
        row["evaluable_A_B"] = bool(row["plasma"] and complete and row["corriente_lector_valida"])
        row["estado"] = "vacio" if shot in VACUUMS else "plasma_evaluable" if row["evaluable_A_B"] else "datos_incompletos"
        row["motivo"] = "" if row["evaluable_A_B"] else "control sin plasma" if shot in VACUUMS else "canales Mirnov incompletos o adquisición inválida"
        rows.append(row)
        print(f"Inventario {shot}: {row['estado']}", flush=True)
    compatibility = []
    paths = {int(p.stem[:4]):p for p in files}
    for row in rows:
        for vac in VACUUMS:
            if vac not in paths or row["shot"] in VACUUMS:
                continue
            shot = row["shot"]
            equal_drives = drives[shot] == drives[vac]
            aligned = True
            max_delta = 0.
            with h5py.File(paths[shot]) as f, h5py.File(paths[vac]) as v:
                for coil in COILS:
                    t=f[f"magnetic_probes/{coil}/time"][:].astype(float)
                    tv=v[f"magnetic_probes/{coil}/time"][:].astype(float)
                    if t.shape!=tv.shape or len(t)<2:
                        aligned=False
                    else:
                        delta=float(np.max(np.abs(t-tv))); max_delta=max(max_delta,delta)
                        aligned &= delta <= np.median(np.diff(t))/4
            ok = bool(equal_drives and aligned and row["mirnov_completas"])
            compatibility.append(dict(shot=shot,shot_vacio=vac,programacion_igual=equal_drives,
                ejes_compatibles=bool(aligned),max_delta_ms=max_delta,compatibilidad_operativa=ok,
                compatibilidad_fisica="condicional; faltan calibración/polaridades y equivalencia física completa",
                diferencias_programacion=";".join(k for k,v in drives[shot].items() if drives[vac].get(k)!=v)))
        options=[c for c in compatibility if c['shot']==row['shot'] and c['compatibilidad_operativa']]
        row['shot_vacio_propuesto']=4261 if any(c['shot_vacio']==4261 for c in options) else options[0]['shot_vacio'] if options else np.nan
        row['vacio_compatible_operativo']=bool(options)
        if row['evaluable_A_B'] and not options:
            row['evaluable_A_B']=False; row['estado']='pendiente_revision'; row['motivo']='sin referencia de vacío operacionalmente compatible para lector histórico'
    # Descargas conocidas por registros derivados, sin inventar archivos crudos.
    old = ROOT / 'results/sochifi_campaign_23_27khz_7p3_12ms/individual'
    for directory in sorted(old.glob('*')):
        if directory.is_dir() and directory.name.isdigit() and int(directory.name) not in paths:
            rows.append(dict(shot=int(directory.name),archivo_disponible=False,estado='no_disponible',
                evaluable_A_B=False,motivo='sólo registro derivado; no hay NXS local'))
    frame=pd.DataFrame(rows).sort_values('shot')
    write_csv(BASE/'inventario_descargas.csv',frame)
    write_csv(EXP/'auditoria/calidad_canales.csv',pd.DataFrame(channels))
    write_csv(EXP/'auditoria/compatibilidad_vacios.csv',pd.DataFrame(compatibility))
    write_json(EXP/'auditoria/programacion.json',drives)
    write_json(EXP/'auditoria/entorno.json',dict(python=sys.version,executable=sys.executable,
        metodologia_commit=methodology_revision(),
        reference_sha256=sha(TEMPLATE),mirnov_sha256=sha(ROOT/'scripts/mirnov.py'),
        kernel_argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
        paquetes={x:__import__(x).__version__ for x in ['numpy','scipy','pandas','matplotlib','h5py','nbclient','nbformat']}))
    if not PARAMETERS.exists():
        parameters=[]
        for row in rows:
            if not row.get('evaluable_A_B'): continue
            shot=row['shot']
            parameters.append(dict(shot=shot,shot_vacio=row['shot_vacio_propuesto'],desfase_ms=1.93,
                t_inicio_A_ms=2.,t_final_A_ms=21.,t_inicio_B_ms=2.,t_final_B_ms=21.,
                t_inicio_ms=7.3 if shot==4241 else np.nan,t_final_ms=9.5 if shot==4241 else np.nan,
                frecuencia_modo_Hz=25080 if shot==4241 else np.nan,lowcut_Hz=23080 if shot==4241 else np.nan,
                highcut_Hz=27080 if shot==4241 else np.nan,max_lag_muestras=20,nperseg=128,noverlap=64,nperseg_fase=96,
                n_muestras_estimado=374 if shot==4241 else np.nan,
                busqueda_min_kHz=20.,busqueda_max_kHz=84.,grafico_f_min_kHz=0.,grafico_f_max_kHz=84.,
                nperseg_espectrograma=128,acf_margen_y=1.1,
                estado='referencia_establecida' if shot==4241 else 'pendiente_revision',
                justificacion='Valores definitivos de referencia conservados; fase 2 bloqueada' if shot==4241 else 'Exploración amplia A/B; parámetros definitivos pendientes',
                aprobado=shot==4241,ruta_notebook=f'notebooks/campana/analisis_{shot}.ipynb'))
        write_csv(PARAMETERS,pd.DataFrame(parameters))
    return frame


def record_figure(fig, shot, stage, output):
    """Exporta datos ya dibujados por A/B, sin recalcular estimadores."""
    from matplotlib.collections import QuadMesh
    # Los notebooks definitivos antiguos numeran también A/B como A_1/B_1.
    # Conservar sus nombres y escala exploratoria al ejecutar el cuaderno entero.
    if stage in ('A_1', 'B_1'):
        stage = stage[0]
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if stage == 'A':
        config=pd.read_csv(PARAMETERS).set_index('shot').loc[shot]
        scales=[]
        for i,coil in enumerate(COILS):
            ax=fig.axes[i*3+2]
            f=np.asarray(ax.lines[0].get_xdata(),dtype=float)
            amplitude=np.asarray(ax.lines[0].get_ydata(),dtype=float)
            indices=np.flatnonzero((f>=config.busqueda_min_kHz)&(f<=config.busqueda_max_kHz)&np.isfinite(amplitude))
            if not indices.size:
                raise ValueError(f'{shot}/{coil}: no hay bins ACF en la banda de búsqueda')
            peak=int(indices[np.argmax(amplitude[indices])])
            upper=float(amplitude[peak]*config.acf_margen_y)
            if not np.isfinite(upper) or upper<=0:
                raise ValueError(f'{shot}/{coil}: amplitud ACF no positiva para escala vertical')
            ax.set_ylim(0,upper)
            ax.plot(f[peak],amplitude[peak],'o',color='navy',markersize=3)
            ax.text(.98,.96,f'Pico {f[peak]:.2f} kHz; escala {config.busqueda_min_kHz:g}–{config.busqueda_max_kHz:g} kHz',
                    transform=ax.transAxes,ha='right',va='top',fontsize=7)
            scales.append(dict(shot=shot,bobina=coil,busqueda_min_kHz=float(config.busqueda_min_kHz),
                busqueda_max_kHz=float(config.busqueda_max_kHz),frecuencia_pico_kHz=float(f[peak]),
                amplitud_pico_u_a=float(amplitude[peak]),limite_y_superior=upper,
                margen=float(config.acf_margen_y),maximo_espectro_completo_u_a=float(np.nanmax(amplitude)),
                n_bins_sobre_limite_y=int(np.count_nonzero(amplitude>upper))))
        write_csv(output/'A_escalas_y_picos.csv',pd.DataFrame(scales))
    fig.savefig(output/f'{stage}.png',dpi=160)
    fig.savefig(output/f'{stage}.pdf')
    if stage.startswith('A'):
        for i,coil in enumerate(COILS):
            for col,label in [(1,'acf'),(2,'espectro_acf')]:
                line=fig.axes[i*3+col].lines[0]
                write_csv(output/f'{stage}_{coil}_{label}.csv',pd.DataFrame({'x':line.get_xdata(),'y':line.get_ydata()}))
    elif stage.startswith('B'):
        for i,coil in enumerate(COILS):
            line=fig.axes[i*2].lines[0]
            write_csv(output/f'{stage}_{coil}_espectro.csv',pd.DataFrame({'frecuencia_kHz':line.get_xdata(),'amplitud_V':line.get_ydata()}))
            mesh=next(c for c in fig.axes[i*2+1].collections if isinstance(c,QuadMesh))
            coords=mesh.get_coordinates()
            np.savez_compressed(output/f'{stage}_{coil}_espectrograma.npz',tiempo_ms=coords[0,:,0],
                frecuencia_kHz=coords[:,0,1],amplitud=mesh.get_array())


def setup_source(shot):
    return f'''# Configuración de campaña; rutas válidas desde VS Code o desde la raíz.
from pathlib import Path
import sys, os, json
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "notebooks/mirnov/analisis_referencia.ipynb").is_file() and (p / "scripts/mirnov.py").is_file())
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import pandas as pd
import scripts.ejecutar_campana_mirnov as campaign
campaign.PARAMETERS = Path({str(PARAMETERS.resolve())!r})
from scripts.ejecutar_campana_mirnov import record_figure
CONFIG = pd.read_csv(Path({str(PARAMETERS.resolve())!r})).set_index("shot").loc[{shot}].to_dict()
FASE = "exploratoria"
FASE2_AUTORIZADA = False  # Sólo se habilitará tras aprobación explícita del investigador.
%matplotlib inline
import matplotlib.pyplot as plt
from IPython.display import display
_show_original = plt.show
ETAPA_ACTUAL = "configuracion"
def _mostrar_y_conservar(*args, **kwargs):
    record_figure(plt.gcf(), {shot}, ETAPA_ACTUAL, SALIDA)
    return _show_original(*args, **kwargs)
plt.show = _mostrar_y_conservar
print("Fase exploratoria: sólo A/B. No hay pruebas de significancia nuevas.")
'''


def generate_notebook(shot, regression=False):
    """Copia la plantilla, limpia TODAS las salidas y bloquea C–F1."""
    nb=nbformat.read(TEMPLATE,as_version=4)
    for i,c in enumerate(nb.cells):
        c.metadata['indice_referencia']=i
        if c.cell_type=='code': c.execution_count=None; c.outputs=[]
    nb.cells[0].source = nb.cells[0].source.replace('SHOT = 4241',f'SHOT = {shot}').replace(
        'SHOT_VACIO = 4261','SHOT_VACIO = int(CONFIG["shot_vacio"])').replace(
        'DESFASE_MS = 1.93','DESFASE_MS = float(CONFIG["desfase_ms"])').replace(
        'RUTA = Path("datos/shots")','RUTA = ROOT / "datos/shots"').replace(
        'SALIDA = Path(f"resultados/mirnov/{SHOT}")','SALIDA = ROOT / f"resultados/mirnov/exploracion/{SHOT}"')
    nb.cells[0].source += '''
ps.ruta = str(RUTA) + os.sep
# filter_mirnov fija estos valores en su implementación: verificar, no suponer.
assert SHOT_VACIO == 4261 and DESFASE_MS == 1.93, "El lector histórico exige una adaptación explícita para este vacío/desfase"
print("Datos:", RUTA, "Vacío efectivo:", SHOT_VACIO, "Desfase efectivo ms:", DESFASE_MS)
'''
    nb.cells[2].source=nb.cells[2].source.replace('7.5','float(CONFIG["t_inicio_A_ms"])').replace(
        '9.58','float(CONFIG["t_final_A_ms"])').replace('(7, 10)','(CONFIG["t_inicio_A_ms"], CONFIG["t_final_A_ms"])').replace(
        '(23, 27)','(float(CONFIG["busqueda_min_kHz"]), float(CONFIG["busqueda_max_kHz"]))').replace(
        '(0, 50)','(float(CONFIG["grafico_f_min_kHz"]), float(CONFIG["grafico_f_max_kHz"]))')
    nb.cells[2].source='ETAPA_ACTUAL = "A"\n'+nb.cells[2].source
    nb.cells[4].source=nb.cells[4].source.replace('7.5','float(CONFIG["t_inicio_B_ms"])').replace(
        '9.63','float(CONFIG["t_final_B_ms"])').replace(
        '(0, 50)','(float(CONFIG["grafico_f_min_kHz"]), float(CONFIG["grafico_f_max_kHz"]))').replace(
        '(0, 6)','(0, 8)').replace(
        '(23, 28)','(float(CONFIG["busqueda_min_kHz"]), float(CONFIG["busqueda_max_kHz"]))')
    nb.cells[4].source=nb.cells[4].source.replace(
        'nperseg_espectrograma=128','nperseg_espectrograma=int(CONFIG["nperseg_espectrograma"])')
    nb.cells[4].source='ETAPA_ACTUAL = "B"\n'+nb.cells[4].source
    # Evitar que las copias hereden silenciosamente parámetros definitivos de 4241.
    # Estas asignaciones permanecen detrás del bloqueo de aprobación.
    replacements={
        't_inicio = 7.3':'t_inicio = float(CONFIG["t_inicio_ms"])',
        't_final = 9.5':'t_final = float(CONFIG["t_final_ms"])',
        'frecuencia_modo = 25_080':'frecuencia_modo = float(CONFIG["frecuencia_modo_Hz"])',
        'lowcut = frecuencia_modo - ancho_banda':'lowcut = float(CONFIG["lowcut_Hz"])',
        'highcut = frecuencia_modo + ancho_banda':'highcut = float(CONFIG["highcut_Hz"])',
        'max_lag = 20':'max_lag = int(CONFIG["max_lag_muestras"])',
    }
    for old,new in replacements.items(): nb.cells[6].source=nb.cells[6].source.replace(old,new)
    for old,new in [('nperseg = 128','nperseg = int(CONFIG["nperseg"])'),
                    ('noverlap = 64','noverlap = int(CONFIG["noverlap"])'),
                    ('nperseg_fase = 96','nperseg_fase = int(CONFIG["nperseg_fase"])')]:
        nb.cells[14].source=nb.cells[14].source.replace(old,new)
    guard='''if not FASE2_AUTORIZADA:
    raise PermissionError("Fase 2 bloqueada: requiere aprobación explícita de parámetros. No ejecutar C, MC02, E1–E4 ni F1.")
'''
    for c in nb.cells[5:]:
        if c.cell_type=='code' and c.source.strip(): c.source=guard+c.source
    # Las celdas científicas originales posteriores siguen presentes sin ejecutar.
    nb.cells.insert(0,nbformat.v4.new_code_cell(setup_source(shot),metadata={'fase':'configuracion'}))
    row=pd.read_csv(PARAMETERS).set_index('shot').loc[shot]
    window_text=(f"A: {row.t_inicio_A_ms:g}–{row.t_final_A_ms:g} ms; "
                 f"B: {row.t_inicio_B_ms:g}–{row.t_final_B_ms:g} ms")
    nb.cells.insert(0,nbformat.v4.new_markdown_cell(
        f'# Descarga {shot} — exploración A/B\n\nCopia de `analisis_referencia.ipynb`. '
        f'{window_text}, búsqueda de {row.busqueda_min_kHz:g} a {row.busqueda_max_kHz:g} kHz; '
        f'espectros mostrados desde {row.grafico_f_min_kHz:g} hasta {row.grafico_f_max_kHz:g} kHz. '
        f'B: segmento {int(row.nperseg_espectrograma)} muestras. '
        f'Escala vertical ACF: {row.acf_margen_y:g} veces el máximo de la banda de búsqueda; '
        'se conserva el espectro completo, aunque algunos picos de baja frecuencia queden fuera de la escala vertical. '
        'No se estima significancia ni estructura modal en esta fase. '
        'El SNR impreso por B es descriptivo y conserva las bandas de fondo históricas 15–23/27–35 kHz; '
        'no se usa como criterio de selección en la exploración amplia. '
        'El contorno rojo del espectrograma es un nivel gráfico, no un umbral de detección. '
        'Los colores conservan el contraste histórico calculado con 6–12 ms.'))
    extra=[]
    if regression:
        extra.append(nbformat.v4.new_markdown_cell('### Regresión exploratoria 4241\nSólo A/B con los parámetros exactos de referencia; salidas separadas.'))
        original=nbformat.read(TEMPLATE,as_version=4)
        for index,stage in [(2,'A_referencia'),(4,'B_referencia')]:
            expected=''.join(o.get('text','') for o in original.cells[index].get('outputs',[]) if o.output_type=='stream')
            source=f'''import contextlib, io
ETAPA_ACTUAL = {stage!r}
_buffer = io.StringIO()
with contextlib.redirect_stdout(_buffer):
    exec({original.cells[index].source!r})
print(_buffer.getvalue())
assert _buffer.getvalue().strip() == {expected.strip()!r}, "Discrepancia A/B respecto de salidas de referencia"
print("Regresión {stage}: salida numérica idéntica")
'''
            extra.append(nbformat.v4.new_code_cell(source,metadata={'fase':'exploratoria_regresion'}))
    extra.append(nbformat.v4.new_code_cell('''from scripts.ejecutar_campana_mirnov import descriptive_tables
display(descriptive_tables(SHOT, SALIDA))
print("A/B completadas. Etapas posteriores sin ejecutar; pendiente revisión del investigador.")
''',metadata={'fase':'exploratoria_diagnostico'}))
    # Después de B y antes del primer encabezado de C.
    nb.cells[7:7]=extra
    nb.metadata['campana_mirnov']=dict(shot=shot,fase='exploratoria',reference_sha256=sha(TEMPLATE))
    nb.metadata['kernelspec']=dict(name='python3',display_name='Python (Mirnov .venv)',language='python')
    return nb


def descriptive_tables(shot, output):
    """Resume máximos locales de espectros dibujados; no es un detector/test."""
    output=Path(output); rows=[]
    config=pd.read_csv(PARAMETERS).set_index('shot').loc[shot]
    search_min=float(config.busqueda_min_kHz)
    search_max=float(config.busqueda_max_kHz)
    for coil in COILS:
        spectrum = output/f'B_{coil}_espectro.csv'
        if not spectrum.is_file():
            spectrum = output/'figuras'/f'B_{coil}_espectro.csv'
        s=pd.read_csv(spectrum)
        f=s.frecuencia_kHz.to_numpy(); a=s.amplitud_V.to_numpy()
        indices=np.flatnonzero((a[1:-1]>a[:-2])&(a[1:-1]>=a[2:]))+1
        indices=indices[(f[indices]>=search_min)&(f[indices]<=search_max)]
        chosen=[]
        for j in indices[np.argsort(a[indices])[::-1]]:
            if all(abs(f[j]-f[k])>=1 for k in chosen): chosen.append(int(j))
            if len(chosen)==5: break
        for rank,j in enumerate(chosen,1):
            rows.append(dict(shot=shot,bobina=coil,rango=rank,frecuencia_kHz=f[j],amplitud_V=a[j],
                interpretacion='máximo local descriptivo en espectro de ventana configurada; no significancia'))
    table=pd.DataFrame(rows,columns=['shot','bobina','rango','frecuencia_kHz','amplitud_V','interpretacion'])
    write_csv(output/'picos_exploratorios.csv',table)
    return table


def execution_fingerprint(shot):
    p=pd.read_csv(PARAMETERS).set_index('shot').loc[shot]
    fields=['shot_vacio','desfase_ms','t_inicio_A_ms','t_final_A_ms','t_inicio_B_ms','t_final_B_ms',
            'busqueda_min_kHz','busqueda_max_kHz','grafico_f_min_kHz','grafico_f_max_kHz',
            'nperseg_espectrograma','acf_margen_y']
    config={k:p[k].item() if isinstance(p[k],np.generic) else p[k] for k in fields}
    files=[TEMPLATE,ROOT/'scripts/mirnov.py',ROOT/'scripts/procesamiento_senales.py',Path(__file__)]
    inv=pd.read_csv(BASE/'inventario_descargas.csv').set_index('shot')
    for s in [shot,int(p.shot_vacio)]: files.append(ROOT/inv.loc[s,'ruta_datos'])
    return dict(config=config,hashes={str(f.relative_to(ROOT)):sha(f) for f in files})


def execute_exploration(shot, force=False):
    """Kernel limpio por shot; guarda parciales y errores; reanuda por hashes."""
    output=EXP/str(shot); path=NOTEBOOKS/f'analisis_{shot}.ipynb'
    fingerprint=execution_fingerprint(shot)
    manifest=output/'ejecucion.json'
    if manifest.exists() and path.exists() and not force:
        old=json.loads(manifest.read_text(encoding='utf8'))
        if old.get('estado')=='completado_A_B' and old.get('fingerprint')==fingerprint and all(
            (ROOT/p).is_file() and sha(ROOT/p)==digest for p,digest in old.get('archivos',{}).items()):
            print(f'{shot}: reanudación verificada, se conserva notebook ejecutado',flush=True)
            return old
        raise RuntimeError(
            f'{shot}: existe una ejecución previa cuyos hashes o configuración no coinciden. '
            'Se conserva sin recalcular; revisar la trazabilidad del traslado antes de reanudar. '
            'Una reejecución deliberada requiere --forzar.')
    output.mkdir(parents=True,exist_ok=True); NOTEBOOKS.mkdir(parents=True,exist_ok=True)
    # La regresión A/B histórica ya está archivada. En ventanas solicitadas
    # distintas no ejecutar ventanas adicionales fuera del intervalo indicado.
    cfg=fingerprint['config']
    historical_exploration=all(cfg[k]==v for k,v in {
        't_inicio_A_ms':2.,'t_final_A_ms':21.,'t_inicio_B_ms':2.,'t_final_B_ms':21.
    }.items())
    nb=generate_notebook(shot,regression=shot==4241 and historical_exploration)
    nbformat.write(nb,path)
    print(f'{shot}: notebook generado; iniciando kernel limpio',flush=True)
    selected=[c for c in nb.cells if c.cell_type=='markdown' or c.metadata.get('fase','').startswith('exploratoria')
              or c.metadata.get('fase')=='configuracion' or c.metadata.get('indice_referencia',999)<=4]
    run=nbformat.v4.new_notebook(cells=selected,metadata=copy.deepcopy(nb.metadata))
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    start=time.monotonic(); error=''; state='completado_A_B'
    try:
        NotebookClient(run,km=km,timeout=300,startup_timeout=30,resources={'metadata':{'path':str(NOTEBOOKS)}},
                       allow_errors=False).execute()
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'; state='error_A_B'
    finally:
        if km.has_kernel:
            km.shutdown_kernel(now=True)
    executed={c.id:c for c in run.cells}
    nb.cells=[executed.get(c.id,c) for c in nb.cells]
    nbformat.write(nb,path)
    artifacts=[path]+[p for p in output.glob('*') if p.is_file() and p!=manifest]
    record=dict(shot=shot,fase='exploratoria',estado=state,etapa='B' if not error else 'ver notebook parcial',
        segundos=time.monotonic()-start,error=error,fecha_utc=datetime.now(timezone.utc).isoformat(),
        fingerprint=fingerprint,archivos={str(p.relative_to(ROOT)):sha(p) for p in artifacts})
    write_json(manifest,record)
    # Consolidación serial, una fila por shot/fase.
    log=BASE/'registro_procesamiento.csv'
    previous=pd.read_csv(log) if log.exists() else pd.DataFrame()
    if len(previous): previous=previous[~((previous.shot==shot)&(previous.fase=='exploratoria'))]
    line={k:record[k] for k in ['shot','fase','estado','etapa','segundos','error','fecha_utc']}
    line.update(ruta_notebook=str(path.relative_to(ROOT)),ruta_manifest=str(manifest.relative_to(ROOT)),
                configuracion_sha256=hashlib.sha256(json.dumps(fingerprint,sort_keys=True,default=str).encode()).hexdigest())
    write_csv(log,pd.concat([previous,pd.DataFrame([line])],ignore_index=True).sort_values('shot'))
    print(f'{shot}: {state} ({record["segundos"]:.1f} s) {error[:180]}',flush=True)
    return record


DEFINITIVE = BASE / 'definitiva'
APPROVAL = DEFINITIVE / 'aprobacion_parametros.json'


def write_notebook_atomic(nb, path):
    """Evita truncar el notebook ante bloqueos transitorios de Windows/editores."""
    path = Path(path)
    temporary = path.with_name(path.stem+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(nbformat.writes(nb), encoding='utf8')
        for attempt in range(8):
            try:
                os.replace(temporary,path)
                return
            except OSError:
                if attempt == 7: raise
                time.sleep(.1*(attempt+1))
    finally:
        if temporary.exists(): temporary.unlink()


CONFIG_FIELDS = ('shot_vacio', 'desfase_ms', 't_inicio_ms', 't_final_ms',
    'frecuencia_modo_Hz', 'lowcut_Hz', 'highcut_Hz', 'max_lag_muestras',
    'nperseg', 'noverlap', 'nperseg_fase', 'aprobado')
HISTORICAL_CONFIG = dict(t_inicio_ms=7.3, t_final_ms=9.5,
    frecuencia_modo_Hz=25080, lowcut_Hz=23080, highcut_Hz=27080)


def load_config(shot, parameters=None):
    """Lee los parámetros efectivos del CSV, sin aprobación externa."""
    frame = pd.read_csv(parameters if parameters is not None else PARAMETERS)
    if frame.shot.duplicated().any():
        raise ValueError('El CSV contiene shots duplicados')
    rows = frame.loc[frame.shot == shot]
    if len(rows) != 1:
        raise ValueError(f'{shot}: falta en el CSV')
    row = rows.iloc[0].to_dict()
    if str(row['aprobado']).lower() != 'true':
        raise PermissionError(f'{shot}: excluido en el CSV (aprobado=False)')
    for name in CONFIG_FIELDS[:-1]:
        if not np.isfinite(float(row[name])):
            raise ValueError(f'{shot}: valor inválido: {name}')
    if not row['t_inicio_ms'] < row['t_final_ms']:
        raise ValueError('La ventana debe tener duración positiva')
    if not 0 < row['lowcut_Hz'] < row['frecuencia_modo_Hz'] < row['highcut_Hz']:
        raise ValueError('Se requiere 0 < lowcut < frecuencia central < highcut')
    for name in ('shot_vacio', 'max_lag_muestras', 'nperseg', 'noverlap', 'nperseg_fase'):
        if row[name] != int(row[name]) or row[name] < 0:
            raise ValueError(f'Valor entero no negativo requerido: {name}')
    if not (row['nperseg'] >= 2 and row['nperseg_fase'] >= 2
            and row['noverlap'] < row['nperseg']):
        raise ValueError('Segmentos o solapamiento inválidos')
    return row


# Compatibilidad con notebooks existentes; ya no comprueba aprobaciones.
approved_config = load_config


def definitive_fingerprint(shot, historical=False):
    config = approved_config(shot)
    if historical:
        config.update(HISTORICAL_CONFIG)
    fields = CONFIG_FIELDS
    effective = {k: config[k] for k in fields if k != 'shot'}
    files = [TEMPLATE, ROOT/'scripts/mirnov.py', ROOT/'scripts/procesamiento_senales.py',
             Path(__file__)]
    inv = pd.read_csv(BASE/'inventario_descargas.csv').set_index('shot')
    files += [ROOT/inv.loc[s, 'ruta_datos'] for s in (shot, int(config['shot_vacio']))]
    return dict(config=effective, historical=historical,
                csv_parametros=str(PARAMETERS.resolve()), csv_sha256=sha(PARAMETERS),
                hashes={str(p.relative_to(ROOT)): sha(p) for p in files})


def prepare_definitive_notebook(shot, historical=False):
    """Regenera el notebook individual desde la plantilla y el CSV."""
    config = approved_config(shot)
    path = NOTEBOOKS/f'analisis_{shot}.ipynb'
    nb = generate_notebook(shot)
    reference = nbformat.read(TEMPLATE, as_version=4)
    output = DEFINITIVE/('piloto_historico_4241' if historical else str(shot))
    output.mkdir(parents=True, exist_ok=True)
    # Piloto histórico: mismo objeto plantilla/algoritmos y configuración histórica;
    # artefacto de auditoría separado de los notebooks experimentales individuales.
    nb.cells[0].source = (f'# Descarga {shot} — fase definitiva desde CSV\n\n'
        f'Frecuencia PROM EST: {config["frecuencia_modo_Hz"]/1000:.8g} kHz; '
        f'banda {config["lowcut_Hz"]/1000:g}–{config["highcut_Hz"]/1000:g} kHz; ventana {config["t_inicio_ms"]:g}–{config["t_final_ms"]:g} ms. '
        'Se recalculan A/B y las etapas posteriores. Las cuatro señales siguen presentes. '
        'Las entradas vacías del Excel sólo excluyen aportes al promedio. '
        'Selección exploratoria manual: los contrastes posteriores son condicionales a esa selección. '
        'F1 pendiente de compatibilidad física del vacío; no se declara completado.')
    source = f'''from pathlib import Path
import sys, os, json
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'notebooks/mirnov/analisis_referencia.ipynb').is_file() and (p/'scripts/mirnov.py').is_file())
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np
import pandas as pd
import scripts.ejecutar_campana_mirnov as campaign
campaign.PARAMETERS = Path({str(PARAMETERS.resolve())!r})
from scripts.ejecutar_campana_mirnov import load_config, record_figure
CONFIG = load_config({shot}, Path({str(PARAMETERS.resolve())!r}))
FASE = 'definitiva'
FASE2_AUTORIZADA = True
%matplotlib inline
import matplotlib.pyplot as plt
from IPython.display import display, Image
_show_original = plt.show
_conteo_figuras = {{}}
ETAPA_ACTUAL = 'configuracion'
def _mostrar_definitiva(*args, **kwargs):
    _conteo_figuras[ETAPA_ACTUAL] = _conteo_figuras.get(ETAPA_ACTUAL, 0) + 1
    nombre = ETAPA_ACTUAL + '_' + str(_conteo_figuras[ETAPA_ACTUAL])
    record_figure(plt.gcf(), {shot}, ETAPA_ACTUAL if ETAPA_ACTUAL in ('A','B') else nombre, SALIDA/'figuras')
    return _show_original(*args, **kwargs)
plt.show = _mostrar_definitiva
'''
    if historical:
        source += f"CONFIG.update({HISTORICAL_CONFIG!r})\n"
        nb.cells[0].source = '# Piloto histórico 4241\n\nControl con 7.3–9.5 ms y 25080/23080/27080 Hz. No representa la nueva selección de campaña. Se conservan las salidas A/B exploratorias sólo como registro previo; el control numérico histórico ejecuta C–E4.'
    nb.cells[1].source = source
    nb.cells[1].execution_count = None; nb.cells[1].outputs = []
    stage = {6:'C_configuracion', 7:'C', 8:'C_tabla', 10:'MC02', 11:'MC02_tabla',
             12:'MC02_Bonferroni', 14:'E_configuracion', 15:'E_datos', 16:'E1',
             17:'E1_segmentos', 18:'E1_bin', 20:'E2', 22:'E3', 24:'E4',
             25:'E_resumen', 27:'comparacion_fases', 28:'ajustes_modales',
             29:'comparacion_modal', 30:'resumen', 31:'pares', 32:'residuos', 33:'exportacion'}
    for cell in nb.cells:
        i = cell.metadata.get('indice_referencia', -1)
        if i == 0:
            cell.source = reference.cells[0].source.replace('SHOT = 4241',f'SHOT = {shot}').replace(
                'SHOT_VACIO = 4261','SHOT_VACIO = int(CONFIG["shot_vacio"])').replace(
                'DESFASE_MS = 1.93','DESFASE_MS = float(CONFIG["desfase_ms"])').replace(
                'RUTA = Path("datos/shots")','RUTA = ROOT/"datos/shots"').replace(
                'SALIDA = Path(f"resultados/mirnov/{SHOT}")','SALIDA = Path('+repr(str(output))+')')
            cell.source += '\nps.ruta = str(RUTA) + os.sep\nassert SHOT_VACIO == 4261 and DESFASE_MS == 1.93\n'
            cell.execution_count = None; cell.outputs = []
        if cell.cell_type != 'code' or i < 5: continue
        cell.execution_count = None; cell.outputs = []
        cell.source = reference.cells[i].source
        if i in stage:
            cell.source = f'ETAPA_ACTUAL = {stage[i]!r}\n' + cell.source
        if i == 6:
            # Recuperar desde plantilla para que la reanudación no acumule cambios.
            original = nbformat.read(TEMPLATE, as_version=4).cells[i].source
            replacements = {'t_inicio = 7.3':'t_inicio = float(CONFIG["t_inicio_ms"])',
                't_final = 9.5':'t_final = float(CONFIG["t_final_ms"])',
                'frecuencia_modo = 25_080':'frecuencia_modo = float(CONFIG["frecuencia_modo_Hz"])',
                'lowcut = frecuencia_modo - ancho_banda':'lowcut = float(CONFIG["lowcut_Hz"])',
                'highcut = frecuencia_modo + ancho_banda':'highcut = float(CONFIG["highcut_Hz"])',
                'max_lag = 20':'max_lag = int(CONFIG["max_lag_muestras"])'}
            for a,b in replacements.items(): original = original.replace(a,b)
            cell.source = 'ETAPA_ACTUAL = "C_configuracion"\n'+original
        if i == 14:
            for name in ['nperseg','noverlap','nperseg_fase']:
                import re
                cell.source = re.sub(rf'^{name} = \d+',f'{name} = int(CONFIG["{name}"])',cell.source,flags=re.MULTILINE)
        if i == 7:
            cell.source += '''
np.savez_compressed(SALIDA/'C_senales_y_correlaciones.npz', **{
    k:v for k,v in resultado_C.items() if isinstance(v, np.ndarray)})
'''
        if i == 10:
            cell.source += '''
np.savez_compressed(SALIDA/'MC02_distribuciones_nulas.npz',
    **resultado_MC['correlaciones_nulas'])
'''
        if i == 12:
            cell.source += '''
parcial = {'shot': SHOT, 't_inicio_ms':t_inicio, 't_final_ms':t_final,
           'n_muestras':len(time_recorte), 'fs_C_Hz':fs,
           'frecuencia_modo_Hz':frecuencia_modo,'lowcut_Hz':lowcut,'highcut_Hz':highcut,
           'm_C':resultado_C['m'],'max_lag_muestras':max_lag,
           'MC02_N':resultado_MC['n_iteraciones'],'MC02_modo':resultado_MC['modo_subrogados'],
           'MC02_alpha':alpha,'MC02_n_significativos':int(tabla_MC['Significativo'].sum())}
for _,fila in tabla_MC.iterrows():
    bobina=fila['Bobina']
    for nombre,columna in [('r','r_obs'),('p','p_value'),('p_bonferroni','p_bonferroni'),('significativo','Significativo')]:
        parcial[f'MC02_{nombre}_{bobina}']=fila[columna]
for _,fila in tabla_C.iterrows():
    parcial[f'C_r_max_{fila.Bobina}']=fila.Correlacion_max
    parcial[f'C_fase_deg_{fila.Bobina}']=fila.Fase_deg
pd.DataFrame([parcial]).to_csv(SALIDA/'parcial_C_MC02.csv',index=False)
'''
        if i in (16,20,22,24):
            # Estas funciones guardan/cerran figuras: insertarlas en el notebook.
            names = {16:['E1_coherencia.png'],20:['E2_maximo_nulo.png'],
                     22:['E3_fase_cruzada.png'],24:['E4_ajuste_y_confusion.png']}[i]
            cell.source = cell.source.replace('limites_frecuencia_khz=(0, 60)', 'limites_frecuencia_khz=(0, 50)').replace(
                'limites_frecuencia_khz=(15, 35)', 'limites_frecuencia_khz=(0, 50)')
            for name in names: cell.source += f'\ndisplay(Image(filename=str(SALIDA_E/{name!r})))\n'
        if i == 33:
            cell.source = '''ETAPA_ACTUAL = 'exportacion'
# Mismo resumen científico de la plantilla. Consolidación serial fuera del kernel.
resumen.update(F1_estado='pendiente_compatibilidad_fisica',
    MC02_seed=4241,E2_seed=20261114,E4_seed=20261115,
    version_metodologica='v1.0-mirnov',seleccion_exploratoria=True)
df_resumen = pd.DataFrame([resumen])
df_resumen.to_csv(SALIDA/f'resumen_mirnov_{SHOT}.csv', index=False)
display(df_resumen)
print('Exportación individual:', SALIDA)
'''
    nb.cells = [c for c in nb.cells if c.metadata.get('fase') != 'F1_limitacion']
    nb.cells.append(nbformat.v4.new_markdown_cell(
        '### F1 — control instrumental pendiente\n\n'
        'La referencia 4261 tiene programación y ejes temporales compatibles según la auditoría por shot. '
        'La compatibilidad física completa (calibración, polaridades y equivalencia de campos/cadena instrumental) '
        'no está establecida. No se ejecuta ni se declara completado F1. '
        'La sustracción 4261/+1.93 ms del lector histórico se conserva y su interpretación es condicional. '
        'Una coherencia alta por sí sola no demuestra actividad asociada al plasma. '
        'La implementación F1 existente conserva una configuración fija 4241/4261; '
        'su generalización requiere configurar sus dependencias y verificar equivalencia con ese caso, '
        'sin cambiar los estimadores. Los resultados históricos F1 permanecen intactos.',
        metadata={'fase':'F1_limitacion'}))
    # A/B se regeneran y se ejecutan junto con las etapas definitivas.
    nb.metadata['campana_mirnov'].update(fase='definitiva', historical=historical)
    return nb, output


def compatible_orchestration_resume(shot, old, fingerprint, path, historical=False):
    """Acepta mejoras de guardado sólo con celdas científicas AST idénticas.

    No se cambian los hashes antiguos: la evidencia de compatibilidad se guarda
    separadamente. Cualquier cambio en parámetros, datos o ciencia exige repetir.
    """
    previous = copy.deepcopy(old.get('fingerprint',{}))
    current = copy.deepcopy(fingerprint)
    code_path = str(Path(__file__).relative_to(ROOT))
    previous.get('hashes',{}).pop(code_path,None)
    current.get('hashes',{}).pop(code_path,None)
    if previous != current and not compatible_fingerprints(old.get('fingerprint',{}), fingerprint):
        return False
    actual = nbformat.read(path,as_version=4)
    expected,_ = prepare_definitive_notebook(shot,historical)
    old_cells = {c.metadata['indice_referencia']:c for c in actual.cells
                 if c.cell_type=='code' and c.metadata.get('indice_referencia',-1)>=5}
    indices = []
    for cell in expected.cells:
        index = cell.metadata.get('indice_referencia',-1)
        if cell.cell_type!='code' or index<5: continue
        if index not in old_cells: return False
        if ast.dump(ast.parse(cell.source)) != ast.dump(ast.parse(old_cells[index].source)):
            return False
        indices.append(index)
    folder = DEFINITIVE/'auditoria_consolidacion'; folder.mkdir(exist_ok=True)
    write_json(folder/f'{shot}{"_historico" if historical else ""}.json',dict(
        resultado='OK',celdas_cientificas_AST_identicas=indices,
        fingerprint_original=old['fingerprint'],fingerprint_orquestacion_actual=fingerprint,
        motivo='Traslado auditado; parámetros y entradas conservados; celdas científicas AST idénticas y originales preservados.'))
    return True


def execute_definitive(shot, historical=False, force=False):
    """Ejecuta desde kernel limpio C–E4, preserva A/B y registra fallos parciales."""
    fingerprint = definitive_fingerprint(shot, historical)
    output = DEFINITIVE/('piloto_historico_4241' if historical else str(shot))
    manifest = output/'ejecucion.json'
    path = (DEFINITIVE/'piloto_historico_4241.ipynb' if historical
            else NOTEBOOKS/f'analisis_{shot}.ipynb')
    # Sólo se limpian derivados del shot seleccionado dentro de definitiva.
    if output.resolve().parent != DEFINITIVE.resolve():
        raise ValueError('Ruta de resultados fuera de definitiva')
    if output.exists():
        shutil.rmtree(output)
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    nb, output = prepare_definitive_notebook(shot, historical)
    write_notebook_atomic(nb,path)
    selected = [cell for cell in nb.cells if cell.cell_type == 'code' and cell.source.strip()]
    run = nbformat.v4.new_notebook(cells=selected, metadata=copy.deepcopy(nb.metadata))
    km = KernelManager(kernel_name='python3')
    km.kernel_spec.argv = [sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    client = NotebookClient(run, km=km, timeout=3600, startup_timeout=30,
        resources={'metadata':{'path':str(NOTEBOOKS)}}, allow_errors=False)
    start = time.monotonic(); state = 'completado_C_E4'; error = ''; reached = 'configuracion'
    def save_progress(cell, cell_index, **kwargs):
        nonlocal reached
        reached = str(cell.metadata.get('indice_referencia', 'configuracion'))
        executed = {c.id:c for c in run.cells}
        nb.cells = [executed.get(c.id,c) for c in nb.cells]
        write_notebook_atomic(nb,path)
        print(f'{shot}{" histórico" if historical else ""}: celda {reached}', flush=True)
    client.on_cell_executed = save_progress
    print(f'{shot}: iniciando C–E4 {"histórico" if historical else "aprobado"}', flush=True)
    try:
        client.execute()
    except Exception as exc:
        state = 'revision_manual' if 'tres segmentos' in str(exc) else 'error_definitiva'
        error = f'{type(exc).__name__}: {exc}'
    finally:
        if km.has_kernel: km.shutdown_kernel(now=True)
        executed = {c.id:c for c in run.cells}
        nb.cells = [executed.get(c.id,c) for c in nb.cells]
        write_notebook_atomic(nb,path)
    # Conservar resultados C/MC aunque la segmentación bloquee etapas espectrales.
    record = dict(shot=shot, fase='piloto_historico' if historical else 'definitiva', estado=state,
        etapa=reached, segundos=time.monotonic()-start, error=error,
        fecha_utc=datetime.now(timezone.utc).isoformat(),fingerprint=fingerprint,
        commit_ejecucion=git_revision(),
        F1_estado='pendiente_compatibilidad_fisica',
        archivos={str(p.relative_to(ROOT)):sha(p) for p in [path]+list(output.rglob('*'))
                  if p.is_file() and p != manifest})
    write_json(manifest, record)
    log = BASE/'registro_procesamiento.csv'; previous = pd.read_csv(log)
    previous = previous[~((previous.shot == shot)&(previous.fase == record['fase']))]
    line = {k:record[k] for k in ['shot','fase','estado','etapa','segundos','error','fecha_utc']}
    line.update(ruta_notebook=str(path.relative_to(ROOT)),ruta_manifest=str(manifest.relative_to(ROOT)),
        configuracion_sha256=hashlib.sha256(json.dumps(fingerprint,sort_keys=True,default=str).encode()).hexdigest())
    write_csv(log,pd.concat([previous,pd.DataFrame([line])],ignore_index=True).sort_values(['shot','fase']))
    print(f'{shot}: {state} ({record["segundos"]:.1f} s) {error[:180]}',flush=True)
    return record


def verify_historical_pilot():
    """Compara las 106 variables científicas con el CSV histórico sin alterarlo."""
    old = pd.read_csv(BASE/'4241/resumen_mirnov_4241.csv')
    new = pd.read_csv(DEFINITIVE/'piloto_historico_4241/resumen_mirnov_4241.csv')
    assert set(old.columns) <= set(new.columns)
    discrepancies = []
    for name in old.columns:
        a,b = old.loc[0,name],new.loc[0,name]
        same = np.isclose(a,b,rtol=1e-10,atol=1e-10,equal_nan=True) if isinstance(a,(float,int,np.number)) else a == b
        if not same: discrepancies.append(dict(variable=name,historico=a,nuevo=b))
    report = dict(resultado='OK' if not discrepancies else 'DISCREPANCIAS',
        variables=len(old.columns),rtol=1e-10,atol=1e-10,discrepancias=discrepancies,
        originales_preservados=verify_preservation())
    write_json(DEFINITIVE/'verificacion_piloto_historico.json',report)
    if discrepancies: raise AssertionError(f'Discrepancias históricas: {discrepancies}')
    return report


def run_definitive_pilots():
    """Puerta obligatoria de reproducibilidad antes del procesamiento masivo."""
    historical = execute_definitive(4241,historical=True)
    if historical['estado'] != 'completado_C_E4':
        raise RuntimeError('Piloto histórico fallido; no continuar campaña')
    verify_historical_pilot()
    for shot in [4241,4242]:
        record = execute_definitive(shot)
        if record['estado'] != 'completado_C_E4':
            raise RuntimeError(f'Piloto definitivo {shot} fallido; investigar antes de continuar')
    frame = consolidate_definitive()
    report = dict(resultado='OK',shots=[4241,4242],kernel_limpio=True,
        maestros_filas=len(frame),maestro_sin_duplicados=bool(frame.shot.is_unique),
        originales_preservados=verify_preservation())
    write_json(DEFINITIVE/'pilotos_definitivos.json',report)
    return report


def consolidate_definitive():
    """Una fila por shot inventariado; nunca sobreescribe el maestro histórico."""
    inventory = pd.read_csv(BASE/'inventario_descargas.csv').set_index('shot')
    parameters = pd.read_csv(PARAMETERS).set_index('shot')
    rows = []
    historical_columns = pd.read_csv(BASE/'4241/resumen_mirnov_4241.csv',nrows=0).columns
    for shot, inv in inventory.iterrows():
        if shot not in parameters.index:
            continue
        cfg = parameters.loc[shot]
        record = {name:np.nan for name in historical_columns}
        record.update(shot=shot,aprobado=bool(cfg.aprobado),estado_procesamiento='pendiente' if cfg.aprobado else 'excluido_sin_promedio',
            motivo_revision_exclusion=cfg.justificacion,ruta_notebook=cfg.ruta_notebook,
            version_metodologica='v1.0-mirnov',shot_vacio=cfg.shot_vacio,desfase_ms=cfg.desfase_ms,
            t_inicio_ms=cfg.t_inicio_ms,t_final_ms=cfg.t_final_ms,frecuencia_modo_Hz=cfg.frecuencia_modo_Hz,
            lowcut_Hz=cfg.lowcut_Hz,highcut_Hz=cfg.highcut_Hz,n_bobinas_promedio=cfg.get('n_bobinas_promedio',np.nan),
            F1_estado='pendiente_compatibilidad_fisica' if cfg.aprobado else 'no_aplica_excluido',
            seleccion_exploratoria=True,estado_inventario=inv.estado)
        record.update(Ip_max_contextual_kA=inv.get('Ip_max_contextual_kA',np.nan),
            calidad_mirnov_completas=inv.mirnov_completas,
            vacio_compatible_operativo=inv.get('vacio_compatible_operativo',False),
            compatibilidad_fisica_vacio='condicional; pendiente de validacion',
            n_bobinas_disponibles=int(sum(bool(inv[f'{b}_valida']) for b in COILS)))
        if cfg.aprobado:
            record.update(duracion_ms=cfg.t_final_ms-cfg.t_inicio_ms,
                n_muestras=cfg.n_muestras_estimado,E1_nperseg=cfg.nperseg,
                E1_noverlap=cfg.noverlap,E3_nperseg_fase=cfg.nperseg_fase)
        manifest = DEFINITIVE/str(shot)/'ejecucion.json'
        summary = DEFINITIVE/str(shot)/f'resumen_mirnov_{shot}.csv'
        if cfg.aprobado and manifest.exists() and all(
                json.loads(manifest.read_text(encoding='utf8'))['fingerprint']['config'].get(k) == cfg[k]
                for k in CONFIG_FIELDS):
            m = json.loads(manifest.read_text(encoding='utf8'))
            record.update(estado_procesamiento=m['estado'],motivo_revision_exclusion=m['error'])
            if m['estado'] == 'completado_C_E4':
                assert all(matches_historical(ROOT/p,d) for p,d in m['archivos'].items())
                df = pd.read_csv(summary); assert len(df)==1 and df.iloc[0].shot == shot
                for key in ['frecuencia_modo_Hz','lowcut_Hz','highcut_Hz','t_inicio_ms','t_final_ms']:
                    assert np.isclose(df.iloc[0][key],cfg[key],rtol=1e-14,atol=1e-9)
                record.update(df.iloc[0].to_dict())
            elif (DEFINITIVE/str(shot)/'parcial_C_MC02.csv').is_file():
                record.update(pd.read_csv(DEFINITIVE/str(shot)/'parcial_C_MC02.csv').iloc[0].to_dict())
                # Mismas medias descriptivas de la celda 32 de la plantilla,
                # también disponibles cuando E1 no puede ejecutarse.
                record['C_r_max_media'] = np.mean([record[f'C_r_max_{b}'] for b in ['MP1','MP4','MP8']])
                record['MC02_r_media'] = np.mean([record[f'MC02_r_{b}'] for b in ['MP1','MP4','MP8']])
        rows.append(record)
    frame = pd.DataFrame(rows).sort_values('shot')
    assert frame.shot.is_unique
    write_csv(DEFINITIVE/'resumen_campana_mirnov.csv',frame)
    return frame


def main():
    global PARAMETERS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fase',choices=['inventario','exploratoria','definitiva'],required=True)
    parser.add_argument('--shots',nargs='*',type=int)
    parser.add_argument('--forzar',action='store_true')
    parser.add_argument('--parametros', type=Path, default=PARAMETERS, help='CSV de campaña; mismo esquema que parametros_campana.csv')
    args=parser.parse_args()
    PARAMETERS = args.parametros.resolve()
    if args.fase=='definitiva':
        approved = pd.read_csv(PARAMETERS)
        approved = approved.loc[approved.aprobado.astype(bool),'shot'].astype(int).tolist()
        selected = args.shots or approved
        inventory_shots = set(pd.read_csv(BASE/'inventario_descargas.csv').shot)
        for shot in selected:
            if shot not in inventory_shots:
                raise ValueError(f'{shot}: no existe en el inventario')
            load_config(shot)  # Validar todo el lote antes de sobrescribir.
        for shot in selected:
            try: execute_definitive(shot,force=args.forzar)
            except PermissionError: raise
            except Exception as exc: print(f'{shot}: error de orquestación {exc}',flush=True)
        consolidate_definitive()
        return
    if args.fase=='inventario': inventory(); return
    inv=pd.read_csv(BASE/'inventario_descargas.csv')
    allowed=set(inv.loc[inv.evaluable_A_B.fillna(False).astype(bool),'shot'])
    shots=args.shots or sorted(allowed)
    for shot in shots:
        if shot not in allowed:
            print(f'{shot}: no evaluable; se conserva en inventario',flush=True); continue
        try: execute_exploration(shot,force=args.forzar)
        except Exception as exc: print(f'{shot}: error de orquestación {type(exc).__name__}: {exc}',flush=True)
    print('Preservación verificada:',verify_preservation(),'archivos originales',flush=True)


if __name__=='__main__':
    main()
