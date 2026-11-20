import unittest
from unittest.mock import patch

import nbformat
import numpy as np
from IPython.core.interactiveshell import InteractiveShell

from scripts import analizar_shot as cli


class AnalizarShotTests(unittest.TestCase):
    def setUp(self):
        self.config = cli.defaults(4241)
        self.config.update(frecuencia_modo_Hz=25823.75, t_inicio_ms=7.5, t_final_ms=9.62,
                           t_inicio_B_ms=7.5, t_final_B_ms=9.62, n_muestras=360)
        time = np.arange(1000) * .006
        self.signals = [(time, np.sin(time * (i + 1) * 10)) for i in range(4)]

    def test_selection_bounds_band_short_and_nonfinite(self):
        self.assertGreater(cli.validate_selection(self.signals, 25., 1., 3., self.config), 288)
        for frequency, start, end in [(25,3,1), (25,-1,3), (25,1,1.2),
                                      (1,1,3), (83,1,3), (float('nan'),1,3), (25,1,8)]:
            with self.subTest(frequency=frequency, start=start, end=end):
                with self.assertRaises(ValueError):
                    cli.validate_selection(self.signals, frequency, start, end, self.config)

    def test_notebook_compiles_and_does_not_write_campaign_master(self):
        notebook = cli.build_notebook(4241, 'out/4241', self.config)
        nbformat.validate(notebook)
        transformer = InteractiveShell.instance().input_transformer_manager
        for cell in notebook.cells:
            if cell.cell_type == 'code':
                compile(transformer.transform_cell(cell.source), '<notebook>', 'exec')
                self.assertEqual(cell.outputs, [])
        sources = '\n'.join(c.source for c in notebook.cells if c.cell_type == 'code')
        self.assertNotIn('resumen_campana_mirnov.csv', sources)
        self.assertNotIn('CONFIG = approved_config', sources)
        self.assertIn("ROOT / 'out/4241' / \"vde\"", sources)
        self.assertIn('N_iteraciones=10_000', sources)
        self.assertIn('b=1999', sources)
        self.assertIn('n_sim=500', sources)
        self.assertIn('if E_DISPONIBLE:', sources)
        self.assertIn('plt.show = _show_original', sources)

    def test_missing_video_keeps_mirnov_notebook(self):
        config = dict(self.config, shot=4260)
        notebook = cli.build_notebook(4260, 'out/4260', config)
        self.assertTrue(any('Falta el vídeo.' in c.source for c in notebook.cells))
        self.assertTrue(any('resultado_MC =' in c.source for c in notebook.cells))

    def test_initial_notebook_stops_at_a(self):
        notebook = cli.build_preview_notebook(4241, 'out/4241', self.config)
        nbformat.validate(notebook)
        transformer = InteractiveShell.instance().input_transformer_manager
        for cell in notebook.cells:
            if cell.cell_type == 'code':
                compile(transformer.transform_cell(cell.source), '<preview>', 'exec')
        sources = '\n'.join(c.source for c in notebook.cells)
        self.assertIn('analizar_autocorrelacion_y_espectro', sources)
        self.assertNotIn('analizar_espectros_y_espectrogramas', sources)
        self.assertNotIn('resultado_MC', sources)
        self.assertEqual(notebook.metadata.analisis_shot.fase, 'seleccion_previa')

    def test_manual_selection_can_replot_without_changing_selection(self):
        with patch.object(cli, 'preview') as preview, patch('builtins.input',
                side_effect=['1', '3', '25', 'v', '']):
            selection = cli.select_interactively(4241, self.signals, self.config)
        self.assertEqual(selection, (25, 1, 3))
        self.assertEqual(preview.call_count, 2)

    def test_requires_all_explicit_options_before_loading_data(self):
        with patch.object(cli, 'load_signals') as load:
            with self.assertRaises(SystemExit):
                cli.main(['4241', '--frecuencia-khz', '25'])
            load.assert_not_called()

    def test_template_change_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, 'Cambió la plantilla'):
            cli.replace_required('changed', 'expected', 'replacement')


if __name__ == '__main__':
    unittest.main()
