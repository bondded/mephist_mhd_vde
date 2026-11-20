"""Consolida las comparaciones guardadas; no ejecuta ningún notebook."""
from pathlib import Path
from collections import Counter
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ejecutar_verificacion_notebooks import (
    RUN, WORK, baseline_for, compare_array, compare_csv, compare_notebook,
    compare_png, digest, write_json)


def summarize():
    plan = json.loads((RUN/'plan.json').read_text(encoding='utf-8'))
    reports = []
    for record in plan['notebooks']:
        name = record['notebook'].replace('/', '__').removesuffix('.ipynb')
        path = RUN/'comparaciones'/(name+'.json')
        if not path.is_file():
            continue
        progress=RUN/'progreso'/(name+'.json')
        if progress.is_file() and json.loads(progress.read_text(encoding='utf-8'))['estado']=='EJECUTANDO':
            continue
        report = json.loads(path.read_text(encoding='utf-8'))
        for artifact in report.get('artefactos', []):
            actual = WORK/artifact['archivo']
            expected = baseline_for(actual)
            if not expected.is_file():
                continue
            original_hash = digest(expected)
            if actual.suffix == '.csv': result = compare_csv(expected, actual)
            elif actual.suffix in ('.npz', '.npy'): result = compare_array(expected, actual)
            else: result = compare_png(expected, actual)
            artifact.update(result, sha256_original=original_hash, sha256_nuevo=digest(actual),
                            referencia_original=str(expected))
        report['salidas_celdas'] = compare_notebook(ROOT/record['notebook'], WORK/record['notebook'])
        write_json(path, report)
        reports.append(report)
    complete = len(reports) == len(plan['notebooks'])
    protected = json.loads((RUN/'originales_sin_ejecutar.json').read_text(encoding='utf-8'))
    changed = [path for path, expected in protected.items()
               if not Path(path).is_file() or digest(path) != expected]
    scientific, images, text, inline = Counter(), Counter(), Counter(), Counter()
    schema_changes=[]
    for report in reports:
        for artifact in report.get('artefactos', []):
            counter = images if artifact['archivo'].endswith('.png') else scientific
            counter[artifact['estado']] += 1
            if artifact.get('columnas_agregadas') or artifact.get('columnas_faltantes'):
                schema_changes.append(dict(notebook=report['notebook'],archivo=artifact['archivo'],
                    columnas_agregadas=artifact.get('columnas_agregadas',[]),
                    columnas_faltantes=artifact.get('columnas_faltantes',[]),
                    columnas_comunes_identicas=artifact.get('columnas_comunes_identicas')))
        for cell in report['salidas_celdas']:
            text['iguales' if cell['texto_igual_normalizando_rutas_y_metadatos'] else 'distintas'] += 1
            inline['originales']+=cell['imagenes_originales']
            inline['nuevas']+=cell['imagenes_nuevas']
            inline['identicas']+=cell['imagenes_identicas']
            inline['distintas']+=max(cell['imagenes_originales'],cell['imagenes_nuevas'])-cell['imagenes_identicas']
    summary = dict(comprobacion_completa=complete, notebooks_comparados=len(reports),
        total_notebooks=len(plan['notebooks']), originales_intactos=not changed,
        originales_alterados=changed, originales_comprobados=len(protected),
        ejecuciones=dict(Counter(r['estado'] for r in reports)),
        archivos_numericos=dict(scientific), imagenes_png=dict(images), textos_celdas=dict(text),
        imagenes_inline=dict(inline), diferencias_de_esquema=schema_changes,
        rtol_csv=plan['rtol_csv'], atol_csv=plan['atol_csv'],
        criterio_arrays=plan['arrays'], resultados=reports,
        alcance='Se ejecutaron copias aisladas. No se ejecutaron los originales ni se sustituyeron resultados aceptados.')
    write_json(RUN/'informe.json', summary)
    lines = ['# Verificación por ejecución de notebooks', '',
        f"Cuadernos comparados: **{len(reports)}/{len(plan['notebooks'])}**.",
        f"Archivos originales comprobados: **{len(protected)}**. Originales intactos: **{not changed}**.", '',
        'Se ejecutan copias en `workspace/`; los originales permanecen sin ejecutar.',
        'Se conservan semillas, ventanas, filtros y números de iteraciones.', '',
        f'Archivos numéricos: `{dict(scientific)}`.', f'PNG: `{dict(images)}`.',
        f'Imágenes dentro de notebooks: `{dict(inline)}`.', '',
        'Los CSV se comparan primero exactamente y después con rtol=atol=1e-12 por serialización decimal. '
        'NPY/NPZ requieren igualdad exacta. Los PNG se comparan por dimensiones y píxeles.',
        'En textos sólo se normalizan rutas, identificadores temporales del kernel, hashes SHA256 y direcciones de memoria. '
        'Las diferencias restantes se conservan en los JSON de comparación.', '',
        '| Cuaderno ejecutado | Ejecución | CSV/arrays distintos | PNG distintos | Imágenes inline distintas |',
        '| --- | --- | ---: | ---: | ---: |']
    for report in reports:
        bad_numeric = sum(a['estado'] in ('DIFERENTE','ERROR_COMPARACION') and not a['archivo'].endswith('.png')
                          for a in report.get('artefactos', []))
        bad_images = sum(a['estado']=='RENDER_DISTINTO' for a in report.get('artefactos', []))
        bad_inline=sum(max(c['imagenes_originales'],c['imagenes_nuevas'])-c['imagenes_identicas'] for c in report['salidas_celdas'])
        lines.append(f"| [{report['notebook']}](workspace/{report['notebook']}) | {report['estado']} | {bad_numeric} | {bad_images} | {bad_inline} |")
    lines += ['', '## Paradas previstas', '',
        '- 4248 conserva C/MC02 y se detiene al exigir tres segmentos para E1–E4.',
        '- 4250 y 4264 ejecutan A/B y conservan el bloqueo de la fase definitiva.',
        '- Los intentos fallidos por rutas se conservan en `intentos_previos/`.', '',
        'Los resultados detallados, errores, diferencias por columna y salidas de cada celda están en `comparaciones/`.']
    if schema_changes:
        lines += ['', '## Diferencias de esquema', '']
        for item in schema_changes:
            lines.append(f"- `{item['archivo']}`: agregadas {item['columnas_agregadas']}; faltantes {item['columnas_faltantes']}; columnas comunes idénticas: {item['columnas_comunes_identicas']}.")
    panel=next((r for r in reports if r['notebook'].endswith('VDE_07_panel_optico_editable.ipynb')),None)
    if panel:
        differences=[c for c in panel['salidas_celdas'] if c['imagenes_identicas'] < min(c['imagenes_originales'],c['imagenes_nuevas'])]
        if differences:
            lines += ['', '## Panel óptico editable: diferencia de presentación', '',
                'El código conservado usa `FIGSIZE=(8, 5.2)` y `DPI=150`; la ejecución genera una figura '
                'de 1200×780 antes del recorte. La salida original guardaba una figura de 1650×780. '
                'Los observables y perfiles de entrada coinciden exactamente; no se cambia FIGSIZE para forzar igualdad visual.',
                '[Imagen original](panel_vde_original.png) · [Imagen ejecutada](panel_vde_nuevo.png)']
            for cell in differences:
                lines.append(f"- Celda {cell['celda']}: PNG original {cell['dimensiones_originales']}; PNG nuevo {cell['dimensiones_nuevas']}.")
    (RUN/'informe.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'resultados'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    summarize()
