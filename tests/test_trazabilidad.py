import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import trazabilidad as t
from scripts import ejecutar_campana_mirnov as campaign


class TrasladoTests(unittest.TestCase):
    def test_certificado_exige_ambos_archivos_intactos(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original, current = root/'original.txt', root/'actual.txt'
            original.write_bytes(b'original')
            current.write_bytes(b'rutas corregidas')
            old_hash, new_hash = t.digest(original), t.digest(current)
            certificate = root/'certificado.json'
            certificate.write_text(json.dumps(dict(resultado='OK', archivos={
                'actual.txt': dict(sha256_consolidado=new_hash,
                                  originales={old_hash: ['original.txt']})})), encoding='utf-8')
            with patch.object(t, 'ROOT', root), patch.object(t, 'CERTIFICATE', certificate):
                self.assertTrue(t.matches_historical(current, old_hash))
                self.assertFalse(t.matches_historical(current, 'hash desconocido'))
                current.write_bytes(b'modificado despues de certificar')
                self.assertFalse(t.matches_historical(current, old_hash))
                current.write_bytes(b'rutas corregidas')
                original.write_bytes(b'original alterado')
                self.assertFalse(t.matches_historical(current, old_hash))

    def test_fingerprint_rechaza_cambios_de_configuracion_y_entradas(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root/'entrada.txt'
            data.write_bytes(b'datos')
            fp = dict(config={'semilla': 4241}, hashes={'entrada.txt': t.digest(data)})
            with patch.object(t, 'ROOT', root):
                self.assertTrue(t.compatible_fingerprints(fp, fp))
                self.assertFalse(t.compatible_fingerprints(fp, dict(fp, config={'semilla': 4242})))
                data.write_bytes(b'otra entrada')
                self.assertFalse(t.compatible_fingerprints(fp, fp))

    def test_git_ausente_no_impide_el_analisis(self):
        with patch.object(campaign.subprocess, 'run', side_effect=FileNotFoundError):
            self.assertIsNone(campaign.git_revision())
        with patch.object(campaign, 'git_revision', return_value=None):
            self.assertEqual(campaign.methodology_revision(), '284adde7733d76e56b32fae000e08e192e536c3a')
