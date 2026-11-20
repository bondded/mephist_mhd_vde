"""Ejecuta únicamente A y exporta figuras locales sin tocar la campaña."""
from pathlib import Path
import argparse
import json
import sys
import os
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from scripts import ejecutar_campana_mirnov as campaign


def annotate_peaks(ax, shot, coil):
    """Etiqueta bins máximos locales sin interpolación ni umbrales científicos."""
    frequency = np.asarray(ax.lines[0].get_xdata())
    amplitude = np.asarray(ax.lines[0].get_ydata())
    peaks, _ = find_peaks(amplitude)
    peaks = peaks[(frequency[peaks] >= 10) & (frequency[peaks] <= 50)
                  & np.isfinite(amplitude[peaks])]
    ax.plot(frequency[peaks], amplitude[peaks], 'o', color='navy', markersize=1.5)
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    occupied = [text.get_window_extent(renderer).expanded(1.02, 1.1) for text in ax.texts]
    records = []
    for order, peak in enumerate(peaks):
        label = f'({frequency[peak]:.3f}, {amplitude[peak]:.4g})'
        annotation = ax.annotate(label, (frequency[peak], amplitude[peak]),
            xytext=(0, 6), textcoords='offset points', fontsize=3,
            ha='center', va='center', color='navy', annotation_clip=False,
            arrowprops=dict(arrowstyle='-', color='0.4', lw=0.25),
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.2))
        # Buscar una posición dentro del eje sin superponer etiquetas anteriores.
        sign = 1 if order % 2 == 0 else -1
        candidates = [(dx, sign*dy*direction) for dy in (6, 12, 18, 24, 30, 40, 50)
                      for direction in (1, -1) for dx in (0, -12, 12, -24, 24, -36, 36)]
        chosen = None
        for offset in candidates:
            annotation.set_position(offset)
            annotation.update_positions(renderer)
            annotation.update_bbox_position_size(renderer)
            box = annotation.get_bbox_patch().get_window_extent(renderer).expanded(1.04, 1.15)
            if (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
                    and not any(box.overlaps(other) for other in occupied)):
                chosen = box
                break
        if chosen is None:
            raise RuntimeError(f'{shot}/{coil}: no se pudo ubicar la etiqueta {label}')
        occupied.append(chosen)
        records.append(dict(shot=shot, bobina=coil, frecuencia_kHz=float(frequency[peak]),
                            amplitud_u_a=float(amplitude[peak]), etiqueta=label))
    return records


def save_figure_atomic(fig, path, **kwargs):
    """Escribe completos los archivos y reintenta bloqueos transitorios de Windows."""
    path = Path(path)
    temporary = path.with_name(f'.{path.stem}.{uuid.uuid4().hex}{path.suffix}')
    try:
        fig.savefig(temporary, **kwargs)
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                break
            except OSError:
                if attempt == 7:
                    raise
                time.sleep(0.25)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parametros', type=Path, default=campaign.PARAMETERS)
    parser.add_argument('--salida', type=Path, default=ROOT/'exploración')
    args = parser.parse_args()
    campaign.PARAMETERS = args.parametros.resolve()
    output = args.salida.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(campaign.PARAMETERS)
    if frame.shot.duplicated().any():
        raise ValueError('Shots duplicados en el CSV')
    inventory = pd.read_csv(campaign.BASE/'inventario_descargas.csv').set_index('shot')
    frame[['shot','t_inicio_A_ms','t_final_A_ms']].to_csv(output/'ventanas_A.csv', index=False)
    records = []
    original_show = plt.show
    for row in frame.itertuples(index=False):
        shot = int(row.shot)
        record = dict(shot=shot, inicio_ms=None, final_ms=None)
        valid = (pd.notna(row.t_inicio_A_ms) and pd.notna(row.t_final_A_ms)
                 and row.t_inicio_A_ms < row.t_final_A_ms)
        if not valid or shot not in inventory.index or not inventory.loc[shot,'evaluable_A_B']:
            record.update(estado='no_evaluable', motivo='Sin ventana A válida o datos no evaluables según inventario')
        else:
            record.update(inicio_ms=float(row.t_inicio_A_ms), final_ms=float(row.t_final_A_ms))
            try:
                nb = campaign.generate_notebook(shot)
                setup = next(c.source for c in nb.cells if c.metadata.get('fase') == 'configuracion')
                setup = '\n'.join(line for line in setup.splitlines() if not line.startswith('%'))
                scope = {'__name__': '__exploracion__'}
                exec(compile(setup, '<configuracion A>', 'exec'), scope)
                initialization = next(c.source for c in nb.cells if c.metadata.get('indice_referencia') == 0)
                initialization = initialization.replace(
                    'SALIDA = ROOT / f"resultados/mirnov/exploracion/{SHOT}"',
                    f'SALIDA = Path({str(output)!r})')
                exec(compile(initialization, '<datos A>', 'exec'), scope)
                scope['ETAPA_ACTUAL'] = f'A_{shot}'
                # El exportador reconoce A para conservar el tratamiento gráfico existente.
                def save_figure(*args, **kwargs):
                    folder = output/str(shot)
                    campaign.record_figure(plt.gcf(), shot, 'A', folder)
                    fig = plt.gcf()
                    scales = []
                    peak_records = []
                    for i, coil in enumerate(campaign.COILS):
                        ax = fig.axes[i*3+2]
                        frequency = np.asarray(ax.lines[0].get_xdata())
                        amplitude = np.asarray(ax.lines[0].get_ydata())
                        indices = np.flatnonzero((frequency >= 10) & (frequency <= 50)
                                                 & np.isfinite(amplitude))
                        if not indices.size:
                            raise ValueError(f'{shot}/{coil}: sin espectro entre 10 y 50 kHz')
                        peak = indices[np.argmax(amplitude[indices])]
                        upper = float(amplitude[peak] * row.acf_margen_y)
                        if upper <= amplitude[peak]:
                            upper = float(amplitude[peak] * 1.1)
                        ax.set_ylim(0, upper)
                        ax.lines[1].set_data([frequency[peak]], [amplitude[peak]])
                        ax.texts[-1].set_text(f'Pico {frequency[peak]:.2f} kHz; escala 10–50 kHz')
                        scales.append(dict(shot=shot, bobina=coil, busqueda_min_kHz=10,
                            busqueda_max_kHz=50, frecuencia_pico_kHz=float(frequency[peak]),
                            amplitud_pico_u_a=float(amplitude[peak]), limite_y_superior=upper,
                            n_bins_sobre_limite_y_10_50=int(np.count_nonzero(amplitude[indices] > upper))))
                        peak_records.extend(annotate_peaks(ax, shot, coil))
                    pd.DataFrame(scales).to_csv(folder/'A_escalas_y_picos.csv', index=False)
                    pd.DataFrame(peak_records, columns=['shot', 'bobina', 'frecuencia_kHz',
                        'amplitud_u_a', 'etiqueta']).to_csv(folder/'A_picos_10_50_kHz.csv', index=False)
                    save_figure_atomic(fig, folder/'A.png', dpi=160)
                    save_figure_atomic(fig, folder/'A.pdf')
                    save_figure_atomic(fig, output/f'A_{shot}.png', dpi=160)
                plt.show = save_figure
                source = next(c.source for c in nb.cells if c.metadata.get('indice_referencia') == 2)
                exec(compile(source, '<parte A>', 'exec'), scope)
                if not (output/f'A_{shot}.png').is_file():
                    raise RuntimeError('La parte A no produjo figura')
                record.update(estado='completado_A', figura=f'A_{shot}.png')
            except Exception as exc:
                record.update(estado='error_A', motivo=f'{type(exc).__name__}: {exc}')
            finally:
                plt.show = original_show
                plt.close('all')
        records.append(record)
        (output/'estado_ejecucion.json').write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'{shot}: {record["estado"]}', flush=True)
    if any(r['estado'] == 'error_A' for r in records):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
