"""Assemble campaign accounting and a readable report from completed exports only."""

import argparse
from collections import Counter
import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd

from .campaign import inventory, sha256, write_json


def markdown_table(table):
    def cell(value):
        if pd.isna(value): return '—'
        if isinstance(value,float): return f'{value:.4f}'
        return str(value).replace('|','/').replace('\n',' ')
    rows = ['| '+' | '.join(table.columns)+' |',
            '| '+' | '.join(['---']*len(table.columns))+' |']
    rows.extend('| '+' | '.join(cell(v) for v in row)+' |' for row in table.itertuples(index=False,name=None))
    return '\n'.join(rows)


def build_campaign_report(output,reviews_path,*,data_directory=None):
    """No video redecoding, moment recomputation or synchronization refitting."""
    output=Path(output)
    reviews=json.loads(Path(reviews_path).read_text(encoding='utf-8'))
    reviewed=[]
    for r in reviews:
        reviewed.append(dict(shot=r['shot'],reviewed_n_frames=r.get('n_frames'),
            annotation_interval_confirmed=r.get('annotations_confirmed',False),
            reviewed_frame_interval_ms=r.get('frame_interval_ms'),
            annotation_duration_mismatch=r.get('annotation_duration_mismatch',False),
            initial_dark_count=len(r.get('initial',[])),final_dark_count=len(r.get('final',[])),
            initial_dark_indices=json.dumps(r.get('initial',[])),
            final_dark_indices=json.dumps(r.get('final',[])),
            review_note=r.get('note',''),annotation_note=r.get('annotation_note','')))
    review_table=pd.DataFrame(reviewed)
    if not reviewed:
        review_table=pd.DataFrame({'shot':pd.Series(dtype='int64')})
    review_table.to_csv(output/'review_summary.csv',index=False)
    summary=pd.read_csv(output/'campaign_summary.csv')
    summary=summary.drop(columns=list(set(review_table.columns)-{'shot'}),errors='ignore').merge(review_table,on='shot',how='left',validate='one_to_one')
    inv=pd.read_csv(output/'campaign_inventory.csv')
    if data_directory is not None:
        inv,diagnostics=inventory(data_directory)
        inv.to_csv(output/'campaign_inventory.csv',index=False)
        diagnostics.to_csv(output/'diagnostic_availability.csv',index=False)
    columns=['video_count','nxs_count','visible_emission_available','mirnov_channel_count','mirnov_channels']
    summary=summary.drop(columns=columns,errors='ignore').merge(inv[['shot']+columns],on='shot',validate='one_to_one')
    summary.to_csv(output/'campaign_summary.csv',index=False,na_rep='NaN',float_format='%.12g')
    summary.loc[summary.status!='processed'].to_csv(output/'not_evaluable.csv',index=False)
    successful=summary.loc[summary.status=='processed']
    # A failed/empty campaign still gets a complete accounting report.
    sensitivity_path=output/'sensitivity_summary.csv'
    sensitivity=pd.read_csv(sensitivity_path) if sensitivity_path.exists() else pd.DataFrame()
    flags=Counter(flag for values in successful.quality_flags for flag in json.loads(values))
    counts=pd.DataFrame([dict(indicator=key,n_shots=value) for key,value in sorted(flags.items())],
                        columns=['indicator','n_shots'])
    counts.to_csv(output/'quality_flag_counts.csv',index=False)
    sections=[
        '# Campaña: centroide óptico y emisión visible',
        '## Alcance y método congelado',
        f"Inventario de {len(summary)} descargas; {int(inv.video_available.sum())} videos únicos. "
        f"Se procesaron {len(successful)} descargas; {len(summary)-len(successful)} no evaluables. "
        'Los errores individuales no interrumpen el lote. No se modificaron los módulos ópticos ni el algoritmo de sincronización.',
        f"Emisión visible estructuralmente disponible en {int(inv.visible_emission_available.sum())} descargas; "
        f"Mirnov en {int(inv.mirnov_available.sum())}. De las descargas ópticas procesadas, "
        f"{int(successful.mirnov_available.sum())} disponen también de canales Mirnov. Esta disponibilidad no garantiza calidad ni sincronización magnética.",
        'Principal: media RGB en float, ROI x=[0,480), y=[36,1240), mediana del fondo final revisado por descarga, '
        'sustracción truncada a cero, sin umbral espacial ni normalización por imagen. '
        'Detección L > máximo residual de las referencias oscuras iniciales y finales. '
        'Se conservan todos los fotogramas, y_c_px, z_opt_px=(H−1)−y_c_px, sigma_y_px y el indicador centroid_valid.',
        'Las anotaciones inferiores originales se inspeccionaron para todos los fotogramas disponibles de los 22 videos: '
        'incrementos consecutivos de 100 µs (0,1 ms). t_exp_ms=t0_ms+frame_index×0,1. '
        'Solo se ajusta t0 mediante el máximo global de correlación Pearson, malla de 0,001 ms y promedio centrado fijo de 0,1 ms del fotodiodo. '
        'Este promedio no demuestra el tiempo de exposición. Se usa procesamiento_senales.get_emission sin cambiar su transformación histórica de valor absoluto. '
        'No existe confirmación documental del filtro espectral; el diagnóstico se denomina emisión visible.',
        'Los fondos se eligieron visualmente antes de calcular los resultados nuevos; se excluyeron las transiciones ambiguas. '
        'La política y la revisión se registran con SHA-256. Los indicadores de calidad estaban fijados antes de ejecutar el lote: '
        'r global <0,9; r detectable <0,8; RMSE normalizado >0,2; separación de máximos >0,2 ms; '
        'saturación digital por canal ≥1%; menos de 5 detecciones; menos de 5 imágenes de fondo final; óptimo en el borde. '
        'Son advertencias; no se cambian parámetros ni se descartan automáticamente ajustes por ellas.',
        '## Disponibilidad y exclusiones',
        'campaign_inventory.csv registra video, NXS, emisión visible y canales Mirnov. diagnostic_availability.csv distingue '
        'presencia de grupos y disponibilidad estructural de pares time/data no vacíos con formas compatibles; '
        'otros formatos presentes se marcan por separado, sin afirmar que el diagnóstico esté ausente o calibrado.',
        markdown_table(summary.loc[summary.status!='processed',['shot','reason']]),
        '4258 termina con emisión y no contiene fondo oscuro final; sus 30 imágenes llegan a 2,9 ms aunque el rótulo indique 3,4 ms. '
        'No se imputan imágenes faltantes ni se sustituye el fondo final. '
        '4264 tiene una sola imagen inicialmente oscura y 4265 dos; se documenta la menor representatividad de su fondo S3. '
        'Los canales Mirnov se inventarían únicamente; no se sincronizan ni se procesan sus señales.',
        '## Sincronización y calidad',
    ]
    if len(successful):
        sections.append(markdown_table(successful[['shot','n_frames','n_detectable_frames','t0_ms','pearson_r','pearson_r_detectable_only','normalized_rmse','peak_time_difference_ms']]))
        sections.append(markdown_table(counts))
        sections.append('Un r alto sobre el registro completo puede apoyarse en los fondos oscuros y coexistir con discrepancias de forma o de máximos. '
            'Las correlaciones restringidas a detección y las figuras normalizadas deben revisarse conjuntamente. '
            'Las descargas 4257, 4262 y 4263 muestran discrepancias de forma especialmente visibles. '
            'La precisión de malla de t0 y el intervalo de caída de r no constituyen una incertidumbre estadística ni una validación independiente del disparo.')
    if len(sensitivity):
        sections.extend(['## Sensibilidad metodológica',
            'S1 cambia únicamente media por máximo RGB; S2 únicamente x0=110 px; S3 únicamente fondo final por inicial. '
            'Se usan las intersecciones de detección por pareja, y el mismo t0 principal para todas las configuraciones. '
            'MAE, RMSE, máximo absoluto y sesgo de z_opt se exportan por intervalo. No se vuelve a ajustar el reloj por alternativa. '
            'La siguiente tabla muestra MAE / máximo absoluto en píxeles para todo el intervalo detectable común.',
        ])
        all_scopes=sensitivity.loc[sensitivity.scope=='all']
        matrix=all_scopes.assign(value=all_scopes.apply(lambda r:f'{r.MAE:.3f} / {r.max_abs:.3f}',axis=1)).pivot(index='shot',columns='configuration',values='value').reset_index()
        sections.append(markdown_table(matrix))
        sections.append('4264 presenta la mayor sensibilidad a la exclusión lateral (máximo 104,857 px) y al fondo inicial '
            '(máximo 51,415 px), pese a una buena concordancia temporal. 4265 también es sensible a la exclusión lateral '
            '(máximo 76,554 px). En varias descargas las diferencias aumentan en los extremos de emisión débil. '
            'La coincidencia temporal no demuestra robustez del centroide ante decisiones ópticas.')
        terminal=sensitivity.loc[(sensitivity.scope=='terminal')&sensitivity.terminal_defined]
        sections.append('Se conservan únicamente los intervalos terminales previamente aprobados de 4241, 4242, 4249 y 4251. '
            'En ellos las tres alternativas conservan el signo positivo del desplazamiento óptico neto usando extremos comunes entre configuraciones. '
            'En el resto, terminal_defined=False, terminal_window es desconocido (NaN) y las métricas terminales se marcan como no evaluables. '
            'No se interpreta el desplazamiento del intervalo completo como una fase terminal.')
        if len(terminal):
            sections.append(markdown_table(terminal[['shot','configuration','terminal_start_index','terminal_end_index','terminal_main_net_change_px','terminal_alternative_net_change_px','terminal_direction_preserved']]))
    sections.extend(['## Productos y uso posterior',
        '- observables_consolidated.csv: todos los fotogramas de la configuración principal, tiempos y validez.\n'
        '- observables_all_configurations.csv: los cuatro métodos, con el mismo t0 por descarga.\n'
        '- sensitivity_summary.csv: métricas y estado de evaluación por intervalo.\n'
        '- campaign_summary.csv: sincronización, indicadores, diagnósticos y referencias oscuras.\n'
        '- shots/<descarga>/: CSV individuales, exploración del desfase y figuras sincronizadas, normalizadas y de sensibilidad.\n'
        '- review_summary.csv y reviews_approved.json: decisiones anteriores al procesamiento y evidencias.\n'
        '- original_invariance_checks.csv: regresión contra los cuatro resultados aprobados (generada por campaign_validation).',
        'Estos archivos mantienen claves shot y frame_index para cruces posteriores. Antes de comparar con Mirnov debe verificarse '
        'la compatibilidad de sus relojes y unidades; aquí no se asume esa alineación.',
        '## Límites de interpretación',
        'La robustez metodológica describe cambios al variar decisiones ópticas; no es incertidumbre estadística. '
        'No se estiman intervalos de confianza ni errores de medida. El centroide representa emisión integrada en la línea de visión, '
        'no el eje magnético ni una coordenada física Z_p. Persisten limitaciones por saturación, compresión VP8, '
        'respuesta espectral no documentada, geometría/proyección, selección visual del fondo y posibles diferencias entre '
        'el campo observado por la cámara y el fotodiodo. La sincronización por forma no aporta un disparo independiente. '
        'No se calculan velocidades, tasas de crecimiento ni reconstrucciones magnéticas.',
        '## Figuras por descarga'])
    for shot in successful.shot:
        sections.append(f'### {shot}\n\n![Tres paneles](shots/{shot}/centroid_light_visible_emission.png)\n\n'
            f'[Superposición normalizada](shots/{shot}/normalized_visible_comparison.png) · '
            f'[Sensibilidad](shots/{shot}/sensitivity.png)')
    (output/'campaign_report.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    manifest_path=output/'run_manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['orchestration_source_sha256']={name:sha256(Path(__file__).parent/name)
            for name in ('campaign.py','campaign_report.py','campaign_validation.py')}
        write_json(manifest_path,manifest)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=_REPO_ROOT / 'resultados/vde/campaign')
    parser.add_argument('--reviews',type=Path,default=_REPO_ROOT / 'resultados/vde/campaign/reviews_approved.json')
    parser.add_argument('--data',type=Path,default=_REPO_ROOT / 'datos')
    args=parser.parse_args()
    build_campaign_report(args.output,args.reviews,data_directory=args.data)
