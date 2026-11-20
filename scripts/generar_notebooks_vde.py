"""Crea y ejecuta un notebook por vídeo con el ejecutor VDE ya validado."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nbformat
from nbclient import NotebookClient
import pandas as pd
from scripts.ejecutar_verificacion_notebooks import compare_csv, compare_png

NOTEBOOKS = ROOT / 'notebooks/vde/campana'
OUTPUT = ROOT / 'resultados/vde/por_video'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_notebook(shot):
    cells = [
        nbformat.v4.new_markdown_cell(f'''# VDE — descarga {shot}

Análisis individual de `datos/videos/{shot}.webm` con las configuraciones y revisiones
aprobadas de la campaña. Se conservan todos los fotogramas y los indicadores de validez.
El centroide describe emisión visible proyectada; no representa el eje magnético.

Ejecutar todas las celdas con el kernel **mephist_mhd_vde**. Las salidas se escriben
en `resultados/vde/por_video/{shot}/`, sin sobrescribir la campaña de referencia.
'''),
        nbformat.v4.new_code_cell(f'''from pathlib import Path
import os
import sys
import json
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / "pyproject.toml").is_file() and (p / "vde/campaign.py").is_file()), None)
if ROOT is None:
    raise FileNotFoundError("Abre el notebook dentro de mephist_mhd_vde.")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from vde.campaign import run_campaign, default_policy, sha256

SHOT = {shot}
VIDEO = ROOT / "datos/videos" / f"{{SHOT}}.webm"
REVISIONES = ROOT / "resultados/vde/campaign/reviews_approved.json"
SALIDA = ROOT / "resultados/vde/por_video" / str(SHOT)
REFERENCIA = ROOT / "resultados/vde/campaign/shots" / str(SHOT)
CACHE_ORIGINAL = ROOT / "resultados/vde/multishot"
assert VIDEO.is_file(), VIDEO
print("Vídeo:", VIDEO)
print("Resultados:", SALIDA)
'''),
        nbformat.v4.new_markdown_cell('''## Revisión y método aprobado

ROI principal: x=[0,480), y=[36,1240). Intensidad media RGB, mediana del fondo final
revisado y sustracción truncada a cero. S1 cambia la conversión RGB; S2 el recorte
lateral; S3 el fondo. El intervalo experimental fijo es 0,1 ms.

Las ventanas siguientes son decisiones previas al análisis. Las evidencias visuales
permanecen locales y sus hashes se verifican; no se incrustan fotogramas privados.
'''),
        nbformat.v4.new_code_cell('''revisiones = json.loads(REVISIONES.read_text(encoding="utf-8"))
revision = next((r for r in revisiones if r["shot"] == SHOT), None)
if revision is None:
    raise ValueError(f"Falta revisión aprobada para {SHOT}; no se asignan ventanas automáticamente.")
assert sha256(VIDEO) == revision["video_sha256"], "El vídeo difiere del revisado."
display(pd.DataFrame([{
    "shot": SHOT,
    "fotogramas_revisados": revision.get("n_frames"),
    "intervalo_ms": revision.get("frame_interval_ms"),
    "oscuro_inicial": str(revision.get("initial", [])),
    "oscuro_final": str(revision.get("final", [])),
    "ventana_terminal_aprobada": str(revision.get("terminal", [])),
    "fondo_confirmado": revision.get("background_confirmed", False),
    "nota": revision.get("note", ""),
}]))
'''),
        nbformat.v4.new_markdown_cell('''## Procesamiento, sincronización y sensibilidad

Se llama al mismo ejecutor científico de campaña, limitado a esta descarga.
Para 4241, 4242, 4249 y 4251 se reutilizan los observables ópticos aprobados,
como en la campaña original. En las demás se procesan las cuatro configuraciones.
La sincronización ajusta sólo t0; las alternativas comparten el t0 principal.
Las exclusiones y las ventanas terminales desconocidas se conservan.
'''),
        nbformat.v4.new_code_cell('''resumen = run_campaign(
    ROOT / "datos", SALIDA, REVISIONES,
    legacy_cache=CACHE_ORIGINAL, shots=[SHOT],
)
assert len(resumen) == 1 and int(resumen.iloc[0]["shot"]) == SHOT
PROCESADO = resumen.iloc[0]["status"] == "processed"
CARPETA_DESCARGA = SALIDA / "shots" / str(SHOT)
display(resumen)
if not PROCESADO:
    motivos = {
        "missing_visible_emission_diagnostic": "No hay señal de emisión visible utilizable para la sincronización aprobada.",
        "no_final_dark_reference_video_ends_with_emission": "El vídeo termina con emisión y no contiene una referencia oscura final aprobada.",
    }
    razon = str(resumen.iloc[0].get("reason", ""))
    explicacion = next((text for token, text in motivos.items() if token in razon), razon)
    display(Markdown("### Descarga no evaluable bajo la política aprobada\\n\\n" + explicacion
                     + " No se sustituyen fondos, señales ni ventanas para forzar un resultado."))
'''),
        nbformat.v4.new_markdown_cell('''## Centroide e intensidad por fotograma

z_opt crece hacia arriba en píxeles de imagen. sigma_y mide extensión luminosa,
no incertidumbre del centroide. Se mantienen los fotogramas sin detección y los NaN.
'''),
        nbformat.v4.new_code_cell('''observables = pd.DataFrame()
if PROCESADO:
    observables = pd.read_csv(CARPETA_DESCARGA / "observables.csv")
    columnas = ["frame_index", "t_exp_ms", "z_opt_px", "sigma_y_px", "L", "centroid_valid", "terminal_window"]
    display(observables[columnas])
    display(Image(filename=str(CARPETA_DESCARGA / "centroid_light_visible_emission.png")))
else:
    print("Sin observables sincronizados: se conserva la exclusión indicada arriba.")
'''),
        nbformat.v4.new_markdown_cell('''## Sincronización con emisión visible

El fotodiodo se denomina emisión visible; su filtro espectral no está confirmado.
Se preservan el promedio centrado de 0,1 ms y la malla de desfase de 0,001 ms.
La correlación y la resolución de la malla no son una incertidumbre experimental
ni una validación independiente del disparo.
'''),
        nbformat.v4.new_code_cell('''if PROCESADO:
    metadata = json.loads((CARPETA_DESCARGA / "metadata.json").read_text(encoding="utf-8"))
    metricas = metadata["synchronization"]
    campos = ["t0_ms", "frame_interval_ms", "pearson_r", "pearson_r_detectable_only",
              "normalized_rmse", "peak_time_difference_ms", "best_is_search_boundary"]
    display(pd.DataFrame([{name: metricas.get(name) for name in campos}]))
    display(Image(filename=str(CARPETA_DESCARGA / "normalized_visible_comparison.png")))
    print("Función objetivo completa:", CARPETA_DESCARGA / "offset_scan.csv")
'''),
        nbformat.v4.new_markdown_cell('''## Sensibilidad metodológica y calidad

Se presentan las alternativas aprobadas S1/S2/S3, sin variar las ventanas revisadas.
Para descargas sin fase terminal aprobada, las métricas terminales quedan sin evaluar.
Las banderas de calidad informan limitaciones; no excluyen automáticamente resultados.
'''),
        nbformat.v4.new_code_cell('''if PROCESADO:
    sensibilidad = pd.read_csv(CARPETA_DESCARGA / "sensitivity.csv")
    display(sensibilidad)
    display(Image(filename=str(CARPETA_DESCARGA / "sensitivity.png")))
    flags = json.loads(resumen.iloc[0]["quality_flags"])
    display(pd.DataFrame({"indicador_de_calidad": flags}))
    print("Fase terminal definida:", bool(resumen.iloc[0]["terminal_defined"]))
'''),
        nbformat.v4.new_markdown_cell('''## Comparación con la campaña de referencia

La referencia se lee, nunca se modifica. Se comparan las columnas y valores exportados
con rtol=atol=1e-12 por serialización decimal. Las diferencias de rutas y metadatos de
ejecución no reemplazan la comprobación de los valores científicos.
'''),
        nbformat.v4.new_code_cell('''comparacion = []
if PROCESADO:
    from scripts.ejecutar_verificacion_notebooks import compare_csv
    archivos = ["observables.csv", "observables_main.csv", "observables_S1.csv",
                "observables_S2.csv", "observables_S3.csv", "sensitivity.csv", "offset_scan.csv"]
    for nombre in archivos:
        original, actual = REFERENCIA / nombre, CARPETA_DESCARGA / nombre
        if original.is_file():
            resultado = compare_csv(original, actual)
            comparacion.append({"archivo": nombre, "estado": resultado["estado"]})
        else:
            comparacion.append({"archivo": nombre, "estado": "sin referencia previa"})
    display(pd.DataFrame(comparacion))
    if any(row["estado"] in ("DIFERENTE", "ERROR_COMPARACION") for row in comparacion):
        raise AssertionError("Hay diferencias respecto de la campaña de referencia; revisar los CSV.")
else:
    print("No se fabrican comparaciones numéricas para una descarga no evaluable.")
print("Exportaciones y manifiesto:", SALIDA)
'''),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=dict(
        kernelspec=dict(display_name='mephist_mhd_vde',language='python',name='mephist_mhd_vde'),
        vde_individual=dict(shot=shot,metodo='vde.campaign',revision='reviews_approved.json')))


def generate():
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    videos = sorted((ROOT/'datos/videos').glob('*.webm'))
    shots = [int(video.stem) for video in videos]
    if len(shots) != len(set(shots)):
        raise ValueError('Hay identificadores de vídeo duplicados')
    paths=[]
    for shot in shots:
        path=NOTEBOOKS/f'analisis_{shot}.ipynb'
        if path.exists():
            raise FileExistsError(f'No se sobrescribe un notebook existente: {path}')
        notebook=build_notebook(shot)
        nbformat.validate(notebook)
        nbformat.write(notebook,path)
        paths.append(path)
    print(f'Generados {len(paths)} notebooks en {NOTEBOOKS}',flush=True)
    return paths


def execute(path):
    shot=int(path.stem.split('_')[-1]);start=time.monotonic()
    notebook=nbformat.read(path,as_version=4)
    for cell in notebook.cells:
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
    client=NotebookClient(notebook,timeout=3600,startup_timeout=120,
        kernel_name='mephist_mhd_vde',resources={'metadata':{'path':str(path.parent)}})
    def save(cell,cell_index,**kwargs):
        nbformat.write(notebook,path)
        print(f'{shot}: celda {cell_index}',flush=True)
    client.on_cell_executed=save
    error=None
    try:client.execute()
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    finally:nbformat.write(notebook,path)
    result=dict(shot=shot,notebook=path.relative_to(ROOT).as_posix(),
                ejecucion='ERROR' if error else 'COMPLETADO',error=error,
                segundos=time.monotonic()-start,comparaciones=[])
    summary=OUTPUT/str(shot)/'campaign_summary.csv'
    if summary.is_file():
        row=pd.read_csv(summary).iloc[0]
        result.update(estado_analisis=row['status'],motivo=str(row.get('reason','')))
        if row['status']=='processed':
            actual=OUTPUT/str(shot)/'shots'/str(shot)
            baseline=ROOT/'resultados/vde/campaign/shots'/str(shot)
            for file in sorted(actual.glob('*')):
                old=baseline/file.name
                if file.suffix=='.csv' and old.is_file():
                    result['comparaciones'].append(dict(archivo=file.name,**compare_csv(old,file)))
                elif file.suffix=='.png' and old.is_file():
                    result['comparaciones'].append(dict(archivo=file.name,**compare_png(old,file)))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/f'ejecucion_{shot}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result


def index(results):
    import collections
    lines=['# Análisis VDE por vídeo','',
        'Un notebook por vídeo de `datos/videos/`. Se reutilizan las revisiones, política y métodos aprobados.', '',
        '| Descarga | Notebook | Estado del análisis | Motivo |', '| --- | --- | --- | --- |']
    for item in sorted(results,key=lambda r:r['shot']):
        notebook=ROOT/item['notebook']
        # The index lives next to the notebooks.
        lines.append(f"| {item['shot']} | [{notebook.name}]({notebook.name}) | {item.get('estado_analisis',item['ejecucion'])} | {item.get('motivo','').replace('nan','')} |")
    (NOTEBOOKS/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    summary=dict(notebooks=len(results),ejecuciones=dict(collections.Counter(r['ejecucion'] for r in results)),
        analisis=dict(collections.Counter(r.get('estado_analisis','error') for r in results)),resultados=results)
    (OUTPUT/'resumen_ejecucion.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='resultados'},ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ejecutar',action='store_true')
    parser.add_argument('--existentes',action='store_true',help='Usar notebooks individuales ya generados')
    args=parser.parse_args()
    paths=sorted(NOTEBOOKS.glob('analisis_*.ipynb')) if args.existentes else generate()
    if args.ejecutar:
        results=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures={pool.submit(execute,path):path for path in paths}
            for future in as_completed(futures):
                result=future.result();results.append(result)
                print(f"{result['shot']}: {result['ejecucion']} / {result.get('estado_analisis','error')}",flush=True)
                index(results)
