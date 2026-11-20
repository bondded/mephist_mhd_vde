"""Reconoce traslados auditados sin reemplazar los hashes de las ejecuciones."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
CERTIFICATE = ROOT / 'docs/compatibilidad_traslado.json'


def relative_path(value):
    text = str(value).replace('\\', '/')
    for name in ('mephist-mirnov-validation', 'mephist-vde-analysis', 'mephist_mhd_vde'):
        marker = '/' + name + '/'
        if marker in text:
            text = text.split(marker, 1)[1]
            break
    if text.startswith('datos/datos_4_descargas/'):
        text = ('datos/videos/' if text.endswith('.webm') else 'datos/shots/') + text.split('/')[-1]
    elif text.startswith('notebooks/campana/'):
        text = text.replace('notebooks/campana/', 'notebooks/mirnov/campana/', 1)
    elif text == 'analisis_referencia.ipynb':
        text = 'notebooks/mirnov/analisis_referencia.ipynb'
    elif text == 'coherencia_espectral.ipynb':
        text = 'validacion/e2_coherencia/coherencia_espectral.ipynb'
    elif text.startswith('results/vde/'):
        text = text.replace('results/vde/', 'resultados/vde/', 1)
    elif text.split('/')[0] in ('MC02_aplicacion_4241', 'E_coherencia_4241_resultados',
                                'F1_control_instrumental_4241_resultados'):
        text = 'resultados/validacion/' + text
    return text


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def matches_historical(path, expected):
    """Exige identidad o un traslado certificado con su original todavía intacto."""
    path = Path(path)
    if not path.is_file():
        return False
    actual = digest(path)
    if actual == expected:
        return True
    if not CERTIFICATE.is_file():
        return False
    try:
        relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
        certificate = json.loads(CERTIFICATE.read_text(encoding='utf-8'))
        entry = certificate['archivos'][relative]
        if certificate['resultado'] != 'OK' or actual != entry['sha256_consolidado']:
            return False
        # The archived bytes must still prove the expected historical digest.
        originals = entry['originales'].get(expected, [])
        if any((ROOT / name).is_file() and digest(ROOT / name) == expected
               for name in originals):
            return True
        # Two old notebook-writer versions were not committed, but their exact
        # fingerprints and scientific-cell AST equivalence were audited before
        # consolidation. Require that original audit and the final source bytes.
        proof = entry.get('auditorias_previas', {}).get(expected)
        if not proof:
            return False
        audit_path, source_path = ROOT / proof['archivo'], ROOT / proof['fuente_final']
        if digest(audit_path) != proof['sha256_auditoria'] or digest(source_path) != proof['sha256_fuente_final']:
            return False
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        old = {relative_path(k): v for k, v in audit['fingerprint_original']['hashes'].items()}
        new = {relative_path(k): v for k, v in audit['fingerprint_orquestacion_actual']['hashes'].items()}
        return (audit['resultado'] == 'OK' and old.get(relative) == expected
                and new.get(relative) == proof['sha256_fuente_final']
                and len(audit['celdas_cientificas_AST_identicas']) >= 20)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def compatible_fingerprints(previous, current):
    """Todos los parámetros y todas las entradas deben coincidir; no hay exclusiones."""
    if {k: v for k, v in previous.items() if k != 'hashes'} != {
            k: v for k, v in current.items() if k != 'hashes'}:
        return False
    old = {relative_path(k): v for k, v in previous.get('hashes', {}).items()}
    new = {relative_path(k): v for k, v in current.get('hashes', {}).items()}
    if not old or set(old) != set(new):
        return False
    return all(matches_historical(ROOT / path, old[path])
               and digest(ROOT / path) == new[path] for path in old)
