"""Campaña local Mirnov→VDE con notebook único por descarga y estados separados."""
from pathlib import Path
import argparse
import copy
import json
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient
from jupyter_client import KernelManager
from scripts import analizar_shot as individual
from scripts.generar_notebooks_vde import build_notebook as build_vde

OUTPUT = ROOT/'resultados/campana'


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def execute_stage(cells, notebook, path, stage):
    """Un fallo Mirnov no impide ejecutar VDE en otro kernel limpio."""
    run = nbformat.v4.new_notebook(cells=cells)
    km = KernelManager(kernel_name='python3')
    km.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    client = NotebookClient(run, km=km, timeout=7200, startup_timeout=120,
                            resources={'metadata': {'path': str(ROOT)}})
    def progress(cell, cell_index, **kwargs):
        executed = {c.id: c for c in run.cells}
        notebook.cells = [executed.get(c.id, c) for c in notebook.cells]
        nbformat.write(notebook, path)
        print(f'{path.parent.name} {stage}: celda {cell_index+1}/{len(run.cells)}', flush=True)
    client.on_cell_executed = progress
    try:
        client.execute()
        return dict(estado='completado', razon='')
    except Exception as exc:
        return dict(estado='error', razon=f'{type(exc).__name__}: {exc}')
    finally:
        if km.has_kernel:
            km.shutdown_kernel(now=True)
        progress(None, len(run.cells)-1)


def build(shot, frequency, folder):
    relative = folder.relative_to(ROOT).as_posix()
    config = individual.defaults(shot)
    sections = []
    statuses = {}
    if pd.isna(frequency):
        statuses['mirnov'] = dict(estado='omitido', razon='PROM EST ausente o #DIV/0! en la tabla del investigador')
        sections.append(('mirnov', [nbformat.v4.new_markdown_cell('## Mirnov omitido\n\n'+statuses['mirnov']['razon'])]))
    else:
        try:
            signals = individual.load_signals(shot)
            start, end = config['t_inicio_ms'], config['t_final_ms']
            n = individual.validate_selection(signals, frequency, start, end, config)
            config.update(shot=shot, frecuencia_modo_Hz=float(frequency)*1000,
                lowcut_Hz=float(frequency)*1000-2000, highcut_Hz=float(frequency)*1000+2000,
                n_muestras=n, seleccion='PROM_EST_investigador_2026_11_19',
                t_inicio_A_ms=start, t_final_A_ms=end, t_inicio_B_ms=start, t_final_B_ms=end,
                MC02_seed=4241, E2_seed=20261114, E4_seed=20261115)
            config['fuentes_sha256'] = {str(p.relative_to(ROOT)): individual.digest(p) for p in
                [individual.TEMPLATE, ROOT/'scripts/mirnov.py', ROOT/'scripts/procesamiento_senales.py',
                 ROOT/'datos/shots'/f'{shot}MD.nxs', ROOT/'datos/shots/4261MD.nxs',
                 OUTPUT/'frecuencias_actualizadas.csv']}
            write_json(folder/'configuracion.json', config)
            pd.DataFrame([{k:v for k,v in config.items() if not isinstance(v, dict)}]).to_csv(folder/'parametros.csv',index=False)
            generated = individual.build_notebook(shot, relative, config)
            cells = []
            for cell in generated.cells:
                if cell.cell_type == 'markdown' and cell.source.startswith('## F1'):
                    cells.append(nbformat.v4.new_markdown_cell(cell.source.split('## VDE')[0]))
                    break
                cells.append(cell)
            cells[0].source = cells[0].source.replace('No modifica la aprobación de campaña.',
                'Frecuencia PROM EST transcrita de la tabla del investigador.')
            sections.append(('mirnov', cells))
        except Exception as exc:
            statuses['mirnov'] = dict(estado='no_evaluable', razon=f'{type(exc).__name__}: {exc}')
            sections.append(('mirnov', [nbformat.v4.new_markdown_cell('## Mirnov no evaluable\n\n'+statuses['mirnov']['razon'])]))
    video = ROOT/'datos/videos'/f'{shot}.webm'
    if video.is_file():
        optical = build_vde(shot)
        for cell in optical.cells:
            cell.source = cell.source.replace('ROOT / "resultados/vde/por_video" / str(SHOT)',
                f'ROOT / {relative!r} / "vde"').replace(f'resultados/vde/por_video/{shot}/', f'{relative}/vde/')
        optical.cells.extend([nbformat.v4.new_markdown_cell('## Tasa exponencial óptica terminal\n\n'
            'Ajuste de ln(z óptico) frente al tiempo, exclusivamente en la ventana terminal revisada. '
            'Gamma en ms⁻¹ depende de origen espacial, proyección y calibración; no es una tasa física real.'),
            nbformat.v4.new_code_cell(f'''from scripts.estadistica_campana import fit_terminal_growth
gamma = fit_terminal_growth(ROOT / {relative!r})
display(pd.DataFrame([gamma]))
if gamma['gamma_estado'] == 'evaluado':
    display(Image(filename=str(ROOT / {relative!r} / 'ajuste_exponencial_vde.png')))
''')])
        sections.append(('vde', optical.cells))
    else:
        statuses['vde'] = dict(estado='omitido', razon='No existe vídeo para la descarga')
        sections.append(('vde', [nbformat.v4.new_markdown_cell('## VDE omitido\n\n'+statuses['vde']['razon'])]))
    # La corriente se calcula aunque Mirnov se omita, con el lector y offset existentes.
    current = nbformat.v4.new_code_cell(f'''from pathlib import Path
import sys
ROOT = Path({str(ROOT)!r})
sys.path.insert(0, str(ROOT))
import pandas as pd
import matplotlib.pyplot as plt
from scripts import mirnov, procesamiento_senales as ps
ps.ruta = str(ROOT / 'datos/shots') + '/'
try:
    t, ip, maximum = mirnov.corregir_offset_corriente_plasma({shot})
    pd.DataFrame(dict(t_ms=t, Ip_kA=ip)).to_csv(ROOT/{relative!r}/'corriente_plasma.csv',index=False)
    fig, ax = plt.subplots(figsize=(9,3))
    ax.plot(t, ip); ax.set(xlabel='Tiempo [ms]',ylabel='Corriente de plasma [kA]',title='Descarga {shot}')
    ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(ROOT/{relative!r}/'corriente_plasma.png',dpi=160)
    plt.show()
except Exception as exc:
    (ROOT/{relative!r}/'corriente_no_evaluable.txt').write_text(str(exc),encoding='utf-8')
    print('Corriente no evaluable:',exc)
''')
    sections.append(('corriente', [nbformat.v4.new_markdown_cell('## Corriente de plasma\n\nLector Rogowski y corrección de offset del método de referencia.'), current]))
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
        f'# Campaña combinada — descarga {shot}\n\nOrden de ejecución: Mirnov, VDE y corriente. '
        'Las omisiones y fallos son independientes; no equivalen a ausencia de significancia.')]+
        [c for _, cells in sections for c in cells], metadata=dict(kernelspec=dict(
            name='python3',display_name='Python 3',language='python'),campana_combinada=dict(shot=shot)))
    return notebook, sections, statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shots', nargs='+', type=int)
    parser.add_argument('--repetir', action='store_true', help='Repetir aunque haya un estado previo de este ejecutor')
    args = parser.parse_args()
    source = OUTPUT/'frecuencias_actualizadas.csv'
    table = pd.read_csv(source)
    inventory = pd.read_csv(ROOT/'resultados/mirnov/inventario_descargas.csv')
    shots = sorted(set(table.shot)|set(inventory.shot))
    if args.shots:
        shots = [s for s in shots if s in args.shots]
    for shot in shots:
        folder = OUTPUT/str(shot)
        folder.mkdir(parents=True, exist_ok=True)
        state_path = folder/'estado_campana.json'
        if state_path.exists() and not args.repetir:
            old = json.loads(state_path.read_text(encoding='utf-8'))
            if old.get('fuente_sha256') == individual.digest(source) and old.get('finalizado'):
                print(f'{shot}: ya finalizado; se conserva',flush=True)
                continue
        rows = table.loc[table.shot == shot]
        frequency = rows.iloc[0].PROM_EST_kHz if len(rows) else np.nan
        notebook, sections, statuses = build(shot, frequency, folder)
        path = folder/f'analisis_{shot}.ipynb'
        nbformat.write(notebook, path)
        state = dict(shot=int(shot), frecuencia_kHz=None if pd.isna(frequency) else float(frequency),
            fuente_sha256=individual.digest(source), inicio_utc=datetime.now(timezone.utc).isoformat(),
            finalizado=False, etapas=statuses)
        write_json(state_path, state)
        for stage, cells in sections:
            if stage in statuses:
                continue
            print(f'{shot}: iniciando {stage}',flush=True)
            state['etapas'][stage] = execute_stage(cells, notebook, path, stage)
            if stage == 'mirnov' and state['etapas'][stage]['estado'] == 'completado':
                partial = folder/'mirnov/parcial_C_MC02.csv'
                if partial.is_file() and pd.read_csv(partial).iloc[0].E_estado == 'pendiente_tres_segmentos':
                    state['etapas'][stage] = dict(estado='parcial', razon='C/MC02 completados; E1–E4 pendientes: menos de tres segmentos independientes')
            if stage == 'vde':
                summary = folder/'vde/campaign_summary.csv'
                if summary.is_file():
                    result = pd.read_csv(summary).iloc[0]
                    if result.status != 'processed':
                        state['etapas'][stage] = dict(estado='no_evaluable', razon=str(result.get('reason','')))
            write_json(state_path, state)
        state['finalizado'] = True
        write_json(state_path, state)
        notebook.cells.append(nbformat.v4.new_markdown_cell('## Estado de la descarga\n\n'+
            '\n\n'.join(f'**{name}: {status["estado"]}.** {status["razon"]}' for name,status in state['etapas'].items())))
        nbformat.write(notebook,path)
        print(f'{shot}: FINALIZADO {state["etapas"]}',flush=True)
    records = [json.loads(p.read_text(encoding='utf-8')) for p in OUTPUT.glob('*/estado_campana.json')]
    write_json(OUTPUT/'estado_campana.json', records)


if __name__ == '__main__':
    main()
