"""Análisis individual interactivo; reutiliza las plantillas y métodos existentes."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

TEMPLATE = ROOT / 'notebooks/mirnov/analisis_referencia.ipynb'
PARAMETERS = ROOT / 'resultados/mirnov/parametros_campana.csv'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n', encoding='utf-8')


def defaults(shot):
    """Sólo valores metodológicos y sugerencias; no concede aprobación de campaña."""
    config = dict(shot=shot, shot_vacio=4261, desfase_ms=1.93,
                  max_lag_muestras=20, nperseg=128, noverlap=64, nperseg_fase=96,
                  nperseg_espectrograma=128, busqueda_min_kHz=20.,
                  busqueda_max_kHz=30., grafico_f_min_kHz=0., grafico_f_max_kHz=50.,
                  acf_margen_y=1.1, t_inicio_A_ms=2., t_final_A_ms=21.)
    if PARAMETERS.is_file():
        rows = pd.read_csv(PARAMETERS)
        selected = rows[rows.shot == shot]
        if len(selected):
            row = selected.iloc[0]
            for key in config:
                if key in row and pd.notna(row[key]):
                    config[key] = row[key].item() if hasattr(row[key], 'item') else row[key]
            for key in ('frecuencia_modo_Hz', 't_inicio_ms', 't_final_ms'):
                if key in row and pd.notna(row[key]):
                    config[key] = float(row[key])
    return config


def load_signals(shot):
    from scripts import procesamiento_senales as ps
    for required in (shot, 4261):
        path = ROOT / 'datos/shots' / f'{required}MD.nxs'
        if not path.is_file():
            raise FileNotFoundError(f'Falta el archivo requerido: {path}')
    previous = ps.ruta
    try:
        ps.ruta = str(ROOT / 'datos/shots') + os.sep
        signals = [tuple(np.asarray(v) for v in ps.filter_mirnov(shot, i))
                   for i in range(4)]
    finally:
        ps.ruta = previous
    for time, values in signals:
        if (time.ndim != 1 or len(time) < 2 or time.shape != values.shape
                or not np.all(np.isfinite(time)) or not np.all(np.diff(time) > 0)
                or not np.all(np.isfinite(values))):
            raise ValueError('El shot necesita cuatro señales Mirnov finitas con tiempos crecientes.')
    return signals


def validate_selection(signals, frequency_khz, start, end, config):
    if not all(math.isfinite(v) for v in (frequency_khz, start, end)):
        raise ValueError('La frecuencia y los tiempos deben ser números finitos.')
    if start >= end:
        raise ValueError('El inicio debe ser anterior al final.')
    counts = []
    for time, values in signals:
        if start < time[0] or end > time[-1]:
            raise ValueError(f'Ventana fuera de los datos: {time[0]:g}–{time[-1]:g} ms.')
        selected = (time >= start) & (time <= end)
        count = int(selected.sum())
        # B conserva nperseg=128; no reducir segmentos para forzar una ventana.
        if count < int(config['nperseg_espectrograma']):
            raise ValueError(f'La ventana necesita al menos {int(config["nperseg_espectrograma"])} muestras para B.')
        if np.std(values[selected]) <= 0:
            raise ValueError('Hay una señal constante en la ventana seleccionada.')
        nyquist_khz = .5 / np.mean(np.diff(time[selected]))
        if frequency_khz - 2 <= 0 or frequency_khz + 2 >= nyquist_khz:
            raise ValueError(f'La banda ±2 kHz debe estar entre 0 y {nyquist_khz:g} kHz.')
        counts.append(count)
    return min(counts)


def preview(shot, signals, start, end):
    """Muestra A con el lector histórico ya cargado, sin escribir resultados."""
    from scripts import mirnov
    lo, hi = max(t[0] for t, _ in signals), min(t[-1] for t, _ in signals)
    if not lo <= start < end <= hi:
        raise ValueError(f'Ventana de vista previa fuera de {lo:g}–{hi:g} ms.')
    if min(np.count_nonzero((t >= start) & (t <= end)) for t, _ in signals) < 3:
        raise ValueError('La vista previa necesita al menos tres muestras.')
    mirnov.analizar_autocorrelacion_y_espectro(
        shot, dict(A_tiempo_inicio=start, A_tiempo_corte=end,
                   A_aplicar_ventana=True, A_imprimir_frecuencia=False,
                   A_xlim_row0=(lo, hi), A_ylim_psd_filas=[None] * 4),
        lector_mirnov=lambda shot, coil: signals[coil],
    )


def prompt_number(label, default=None):
    while True:
        answer = input(label + (f' [{default:g}]' if default is not None else '') + ': ').strip()
        try:
            value = float(answer.replace(',', '.')) if answer else float(default)
            if math.isfinite(value):
                return value
        except (TypeError, ValueError):
            pass
        print('Introduce un número finito.')


def select_interactively(shot, signals, config):
    lo, hi = max(t[0] for t, _ in signals), min(t[-1] for t, _ in signals)
    start = max(lo, config['t_inicio_A_ms'])
    end = min(hi, config['t_final_A_ms'])
    if start >= end:
        start, end = lo, hi
    print('Parte A: cierra la figura para introducir la selección en la terminal.')
    preview(shot, signals, start, end)
    while True:
        start = prompt_number('Inicio de ventana (ms)', config.get('t_inicio_ms', start))
        end = prompt_number('Fin de ventana (ms)', config.get('t_final_ms', end))
        frequency = prompt_number('Frecuencia central (kHz)',
                                  config.get('frecuencia_modo_Hz', 25000) / 1000)
        try:
            validate_selection(signals, frequency, start, end, config)
        except ValueError as error:
            print(error)
            continue
        action = input('[Enter] analizar; [v] visualizar A con esta ventana; [c] cambiar: ').strip().lower()
        if action == 'v':
            preview(shot, signals, start, end)
            action = input('[Enter] analizar; [c] cambiar: ').strip().lower()
        if action == '':
            return frequency, start, end


def replace_required(source, old, new):
    if old not in source:
        raise ValueError(f'Cambió la plantilla: no se encuentra {old!r}. Revisar el adaptador.')
    return source.replace(old, new)


def build_preview_notebook(shot, relative_output, config):
    """Primera versión del mismo notebook: sólo configuración y A."""
    reference = nbformat.read(TEMPLATE, as_version=4)
    setup = copy.deepcopy(reference.cells[0])
    setup.source = replace_required(setup.source, 'SHOT = 4241', f'SHOT = {shot}')
    setup.source = replace_required(setup.source, 'SALIDA = Path(f"resultados/mirnov/{SHOT}")',
                                   f'SALIDA = ROOT / {relative_output!r}')
    setup.source += '''
import json
%matplotlib inline
CONFIG = json.loads((SALIDA / 'configuracion.json').read_text(encoding='utf-8'))
ps.ruta = str(ROOT / 'datos/shots') + os.sep
_preview_show = plt.show
def _guardar_previa(*args, **kwargs):
    plt.gcf().savefig(SALIDA / 'A_previa.png', dpi=160)
    return _preview_show(*args, **kwargs)
plt.show = _guardar_previa
'''
    part_a = copy.deepcopy(reference.cells[2])
    for old, new in {
        '7.5': 'CONFIG["t_inicio_A_ms"]', '9.58': 'CONFIG["t_final_A_ms"]',
        '(7, 10)': '(CONFIG["t_inicio_A_ms"], CONFIG["t_final_A_ms"])',
        '(23, 27)': '(CONFIG["busqueda_min_kHz"], CONFIG["busqueda_max_kHz"])',
    }.items():
        part_a.source = replace_required(part_a.source, old, new)
    part_a.source += '\nplt.show = _preview_show\n'
    cells = [nbformat.v4.new_markdown_cell(
        f'# Shot {shot} — selección previa\n\nParte A ejecutada antes de elegir '
        'frecuencia y ventana temporal. Introduce la selección en la terminal; '
        'el mismo notebook se completará con Mirnov y VDE.'), setup,
        copy.deepcopy(reference.cells[1]), part_a]
    for cell in cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    return nbformat.v4.new_notebook(cells=cells, metadata=dict(
        kernelspec=dict(name='mephist_mhd_vde', display_name='mephist_mhd_vde', language='python'),
        analisis_shot=dict(shot=shot, fase='seleccion_previa')))


def execute_notebook(notebook, path):
    try:
        NotebookClient(notebook, timeout=3600, startup_timeout=120,
                       kernel_name='mephist_mhd_vde', resources={'metadata': {'path': str(ROOT)}},
                       on_cell_executed=lambda cell, cell_index, execute_reply:
                           print(f'Celda {cell_index + 1}/{len(notebook.cells)} completada.', flush=True)).execute()
    except Exception as error:
        write_json(path.parent/'estado_ejecucion.json', dict(ejecucion='error',
                   error=f'{type(error).__name__}: {error}'))
        raise
    finally:
        nbformat.write(notebook, path)


def build_notebook(shot, relative_output, config):
    """Adapta configuración y destinos; conserva las celdas de los estimadores."""
    reference = nbformat.read(TEMPLATE, as_version=4)
    cells = [nbformat.v4.new_markdown_cell(
        f'# Análisis por shot — {shot}\n\nSelección manual exploratoria: '
        f'{config["frecuencia_modo_Hz"]/1000:g} kHz, '
        f'{config["t_inicio_ms"]:g}–{config["t_final_ms"]:g} ms, banda ±2 kHz. '
        'Los contrastes Mirnov son condicionales a esta selección. '
        'No modifica la aprobación de campaña. VDE conserva sus ventanas revisadas.')]
    setup = copy.deepcopy(reference.cells[0])
    setup.source = replace_required(setup.source, 'SHOT = 4241', f'SHOT = {shot}')
    setup.source = replace_required(setup.source, 'SALIDA = Path(f"resultados/mirnov/{SHOT}")',
                                   f'SALIDA = ROOT / {relative_output!r} / "mirnov"')
    setup.source += f'''
import json
from IPython.display import display, Image
from scripts import ejecutar_campana_mirnov as campana
%matplotlib inline
OUT_SHOT = ROOT / {relative_output!r}
CONFIG = json.loads((OUT_SHOT / 'configuracion.json').read_text(encoding='utf-8'))
def _con_parametros_locales(funcion, *args, **kwargs):
    anterior = campana.PARAMETERS
    try:
        campana.PARAMETERS = OUT_SHOT / 'parametros.csv'
        return funcion(*args, **kwargs)
    finally:
        campana.PARAMETERS = anterior
ps.ruta = str(ROOT / 'datos/shots') + os.sep
_show_original = plt.show
if hasattr(_show_original, '_shot_original'):
    _show_original = _show_original._shot_original
_conteo_figuras = {{}}
ETAPA_ACTUAL = 'A'
def _guardar_figura(*args, **kwargs):
    etapa = ETAPA_ACTUAL
    _conteo_figuras[etapa] = _conteo_figuras.get(etapa, 0) + 1
    nombre = etapa if etapa in ('A', 'B') else etapa + '_' + str(_conteo_figuras[etapa])
    _con_parametros_locales(campana.record_figure, plt.gcf(), SHOT, nombre, SALIDA / 'figuras')
    return _show_original(*args, **kwargs)
_guardar_figura._shot_original = _show_original
plt.show = _guardar_figura
E_DISPONIBLE = CONFIG['n_muestras'] >= 3 * int(CONFIG['nperseg_fase'])
if not E_DISPONIBLE:
    print('E1–E4 pendientes: menos de tres segmentos independientes de fase. Se conservan A/B/C/MC02.')
'''
    cells.append(setup)
    stages = {2: 'A', 4: 'B', 7: 'C', 10: 'MC02'}
    images = {16:'E1_coherencia.png', 20:'E2_maximo_nulo.png',
              22:'E3_fase_cruzada.png', 24:'E4_ajuste_y_confusion.png'}
    for i, original in enumerate(reference.cells[1:], 1):
        cell = copy.deepcopy(original)
        cell.metadata['indice_referencia'] = i
        if cell.cell_type != 'code':
            cells.append(cell)
            continue
        source = cell.source
        replacements = {}
        if i == 2:
            replacements = {'7.5': 'CONFIG["t_inicio_A_ms"]', '9.58': 'CONFIG["t_final_A_ms"]',
                            '(7, 10)': '(CONFIG["t_inicio_A_ms"], CONFIG["t_final_A_ms"])',
                            '(23, 27)': '(CONFIG["busqueda_min_kHz"], CONFIG["busqueda_max_kHz"])'}
        elif i == 4:
            replacements = {'7.5': 'CONFIG["t_inicio_B_ms"]', '9.63': 'CONFIG["t_final_B_ms"]',
                            '(0, 6)': '(0, 8)',
                            '(23, 28)': '(CONFIG["busqueda_min_kHz"], CONFIG["busqueda_max_kHz"])',
                            'nperseg_espectrograma=128': 'nperseg_espectrograma=int(CONFIG["nperseg_espectrograma"])'}
        elif i == 6:
            replacements = {'t_inicio = 7.3': 't_inicio = CONFIG["t_inicio_ms"]',
                            't_final = 9.5': 't_final = CONFIG["t_final_ms"]',
                            'frecuencia_modo = 25_080': 'frecuencia_modo = CONFIG["frecuencia_modo_Hz"]',
                            'max_lag = 20': 'max_lag = int(CONFIG["max_lag_muestras"])'}
        elif i == 14:
            replacements = {f'{key} = {value}': f'{key} = int(CONFIG["{key}"])'
                            for key, value in [('nperseg',128), ('noverlap',64), ('nperseg_fase',96)]}
        for old, new in replacements.items():
            source = replace_required(source, old, new)
        if i in stages:
            source = f'ETAPA_ACTUAL = {stages[i]!r}\n' + source
        if i == 7:
            source += "\nnp.savez_compressed(SALIDA/'C_senales_y_correlaciones.npz', **{k:v for k,v in resultado_C.items() if isinstance(v, np.ndarray)})\n"
        if i == 10:
            source += "\nnp.savez_compressed(SALIDA/'MC02_distribuciones_nulas.npz', **resultado_MC['correlaciones_nulas'])\n"
        if i == 12:
            source += "\ntabla_C.to_csv(SALIDA/'C_tabla.csv', index=False)\ntabla_MC.to_csv(SALIDA/'MC02_tabla.csv', index=False)\n"
            source += '''
pd.DataFrame([dict(shot=SHOT, n_muestras=CONFIG['n_muestras'],
    frecuencia_modo_Hz=frecuencia_modo, lowcut_Hz=lowcut, highcut_Hz=highcut,
    t_inicio_ms=t_inicio, t_final_ms=t_final, m_C=resultado_C['m'],
    MC02_N=resultado_MC['n_iteraciones'], MC02_seed=4241,
    E_estado='disponible' if E_DISPONIBLE else 'pendiente_tres_segmentos')]).to_csv(
        SALIDA/'parcial_C_MC02.csv', index=False)
'''
        if i in images:
            # Mismos límites gráficos que el ejecutor definitivo actual.
            source = source.replace('limites_frecuencia_khz=(0, 60)', 'limites_frecuencia_khz=(0, 50)').replace(
                'limites_frecuencia_khz=(15, 35)', 'limites_frecuencia_khz=(0, 50)')
            source += f'\ndisplay(Image(filename=str(SALIDA_E / {images[i]!r})))\n'
        if i == 33:
            source = '''resumen.update(F1_estado='pendiente_compatibilidad_fisica',
    MC02_seed=4241, E2_seed=20261114, E4_seed=20261115,
    version_metodologica='v1.0-mirnov', seleccion_exploratoria=True)
df_resumen = pd.DataFrame([resumen])
df_resumen.to_csv(SALIDA / f'resumen_mirnov_{SHOT}.csv', index=False)
display(df_resumen)
'''
        if i >= 14 and source.strip():
            source = 'if E_DISPONIBLE:\n' + '\n'.join('    ' + line for line in source.splitlines())
        cell.source = source
        cell.outputs = []
        cell.execution_count = None
        cells.append(cell)
    cells.append(nbformat.v4.new_code_cell('''plt.show = _show_original
from scripts.ejecutar_campana_mirnov import descriptive_tables
display(_con_parametros_locales(descriptive_tables, SHOT, SALIDA))
MIRNOV_ESTADO = 'completo' if E_DISPONIBLE else 'parcial_C_MC02'
'''))
    cells.append(nbformat.v4.new_markdown_cell(
        '## F1 — pendiente\n\nSe conserva el estado pendiente de compatibilidad física del vacío. '
        'No se generaliza el control histórico 4241/4261.\n\n'
        '## VDE\n\nLa frecuencia y ventana seleccionadas para Mirnov no alteran el procesamiento óptico.'))
    video = ROOT / 'datos/videos' / f'{shot}.webm'
    reviews = ROOT / 'resultados/vde/campaign/reviews_approved.json'
    review = next((r for r in json.loads(reviews.read_text(encoding='utf-8'))
                   if r['shot'] == shot), None) if reviews.is_file() else None
    if video.is_file() and review is not None:
        from scripts.generar_notebooks_vde import build_notebook as build_vde
        optical = build_vde(shot)
        for cell in optical.cells:
            if cell.cell_type == 'code':
                cell.source = cell.source.replace('ROOT / "resultados/vde/por_video" / str(SHOT)',
                                                   f'ROOT / {relative_output!r} / "vde"')
            else:
                cell.source = cell.source.replace(f'resultados/vde/por_video/{shot}/',
                                                   f'{relative_output}/vde/')
            cells.append(cell)
        vde_status = "'completo' if PROCESADO else 'no_evaluable'"
    else:
        reason = 'Falta el vídeo.' if not video.is_file() else 'Falta una revisión óptica aprobada.'
        cells.append(nbformat.v4.new_markdown_cell('### VDE no evaluable\n\n' + reason))
        vde_status = "'no_evaluable'"
    cells.append(nbformat.v4.new_code_cell(f'''estado = dict(shot=SHOT, ejecucion='completada',
    mirnov=MIRNOV_ESTADO, vde={vde_status}, F1='pendiente_compatibilidad_fisica')
(OUT_SHOT / 'estado_ejecucion.json').write_text(
    json.dumps(estado, ensure_ascii=False, indent=2), encoding='utf-8')
display(pd.DataFrame([estado]))
'''))
    for cell in cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    return nbformat.v4.new_notebook(cells=cells, metadata=dict(
        kernelspec=dict(name='mephist_mhd_vde', display_name='mephist_mhd_vde', language='python'),
        analisis_shot=dict(shot=shot, configuracion=f'{relative_output}/configuracion.json',
                           plantilla_sha256=digest(TEMPLATE))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', type=int)
    parser.add_argument('--frecuencia-khz', type=float, help='Selección explícita sin diálogo (requiere --inicio-ms y --fin-ms).')
    parser.add_argument('--inicio-ms', type=float)
    parser.add_argument('--fin-ms', type=float)
    parser.add_argument('--sobrescribir', action='store_true', help='Reemplazar una ejecución propia existente.')
    parser.add_argument('--solo-generar', action='store_true', help='Guardar el notebook sin ejecutarlo.')
    args = parser.parse_args(argv)
    selection = (args.frecuencia_khz, args.inicio_ms, args.fin_ms)
    if any(v is not None for v in selection) and not all(v is not None for v in selection):
        parser.error('Indica juntos --frecuencia-khz, --inicio-ms y --fin-ms.')
    output = ROOT / 'out' / str(args.shot)
    if output.is_symlink() or output.resolve() != ROOT.resolve() / 'out' / str(args.shot):
        parser.error('El destino out/<id> debe permanecer dentro del repositorio, sin enlaces.')
    if output.exists() and not args.sobrescribir:
        parser.error(f'Ya existe {output}. Usa --sobrescribir para reemplazar esta ejecución.')
    if output.exists() and not (output / 'configuracion.json').is_file():
        parser.error('El destino existente no es una ejecución reconocida; no se sobrescribe.')
    if output.exists():
        previous = json.loads((output/'configuracion.json').read_text(encoding='utf-8'))
        if previous.get('shot') != args.shot or previous.get('seleccion') != 'manual_por_shot':
            parser.error('La carpeta no pertenece a este ejecutor y shot; no se sobrescribe.')
    config = defaults(args.shot)
    signals = load_signals(args.shot)
    path = output / f'analisis_{args.shot}.ipynb'
    relative_output = output.relative_to(ROOT).as_posix()
    interactive = args.frecuencia_khz is None
    if interactive:
        lo, hi = max(t[0] for t, _ in signals), min(t[-1] for t, _ in signals)
        config['t_inicio_A_ms'] = max(lo, config['t_inicio_A_ms'])
        config['t_final_A_ms'] = min(hi, config['t_final_A_ms'])
        if config['t_inicio_A_ms'] >= config['t_final_A_ms']:
            config['t_inicio_A_ms'], config['t_final_A_ms'] = lo, hi
        initial = build_preview_notebook(args.shot, relative_output, config)
        nbformat.validate(initial)
        if output.exists():
            import shutil
            shutil.rmtree(output)
        output.mkdir(parents=True)
        write_json(output/'configuracion.json', dict(config, seleccion='manual_por_shot', fase='seleccion_previa'))
        write_json(output/'estado_ejecucion.json', dict(shot=args.shot, ejecucion='preparando_A'))
        nbformat.write(initial, path)
        print(f'Generando el notebook hasta A: {path}', flush=True)
        execute_notebook(initial, path)
        write_json(output/'estado_ejecucion.json', dict(shot=args.shot, ejecucion='esperando_seleccion'))
        print(f'Parte A lista. Puedes abrir el notebook antes de elegir:\n{path}', flush=True)
        selection = select_interactively(args.shot, signals, config)
    frequency, start, end = selection
    count = validate_selection(signals, frequency, start, end, config)
    config.update(shot=args.shot, frecuencia_modo_Hz=frequency * 1000,
                  lowcut_Hz=frequency * 1000 - 2000, highcut_Hz=frequency * 1000 + 2000,
                  t_inicio_ms=start, t_final_ms=end, t_inicio_A_ms=start,
                  t_final_A_ms=end, t_inicio_B_ms=start, t_final_B_ms=end,
                  n_muestras=count, seleccion='manual_por_shot',
                  MC02_seed=4241, E2_seed=20261114, E4_seed=20261115)
    files = [TEMPLATE, Path(__file__), ROOT/'scripts/mirnov.py',
             ROOT/'scripts/procesamiento_senales.py', ROOT/'vde/campaign.py',
             ROOT/'datos/shots'/f'{args.shot}MD.nxs', ROOT/'datos/shots/4261MD.nxs',
             ROOT/'datos/videos'/f'{args.shot}.webm',
             ROOT/'resultados/vde/campaign/reviews_approved.json']
    config['fuentes_sha256'] = {p.relative_to(ROOT).as_posix(): digest(p) for p in files if p.is_file()}
    notebook = build_notebook(args.shot, relative_output, config)
    nbformat.validate(notebook)
    # Construir y validar antes de reemplazar una ejecución previa.
    if output.exists() and not interactive:
        import shutil
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=interactive)
    write_json(output / 'configuracion.json', config)
    pd.DataFrame([{k:v for k,v in config.items() if k != 'fuentes_sha256'}]).to_csv(output/'parametros.csv', index=False)
    nbformat.write(notebook, path)
    write_json(output/'estado_ejecucion.json', dict(shot=args.shot, ejecucion='generada'))
    print(f'Notebook: {path}', flush=True)
    if args.solo_generar:
        return
    print('Ejecutando Mirnov y VDE con las iteraciones originales; puede tardar varios minutos.', flush=True)
    write_json(output/'estado_ejecucion.json', dict(shot=args.shot, ejecucion='en_curso'))
    execute_notebook(notebook, path)
    print((output/'estado_ejecucion.json').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print('\nSelección interrumpida. Se conserva el notebook generado hasta A, si está disponible.')
        sys.exit(130)
