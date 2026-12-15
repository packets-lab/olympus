import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.responsiveness.pdf_references import draw_pdf_references
from benchmarks.responsiveness.recover_pdf_references import _axes, _axis_maps, _curve


class PdfReferenceTest(unittest.TestCase):
    def test_measured_metrics_override_approximations_individually(self):
        curve = {'x': [10, 20, 30], 'pct': [20, 50, 100]}
        artifact = {'schema_version': 1, 'approximate': True, 'references': {
            'cubic': {'label': 'CUBIC', 'metrics': dict.fromkeys(
                ('goodput', 'srtt', 'avg_rtt'), curve)},
            'bbr3': {'label': 'BBR3', 'metrics': {'goodput': curve}},
        }}
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'pdf_reference_cdfs.json').write_text(json.dumps(artifact))
            fig, axes = plt.subplots(1, 3)
            try:
                details = draw_pdf_references(axes, directory, {('cubic', 'goodput')})
                self.assertEqual(details['pdf_reference_metrics'], {
                    'cubic': ['srtt', 'avg_rtt'], 'bbr3': ['goodput']})
                self.assertEqual(details['unavailable_reference_metrics'], {
                    'bbr3': ['srtt', 'avg_rtt']})
                self.assertEqual(axes[0].lines[0].get_label(), 'BBR3 (PDF approx.)')
                self.assertEqual(axes[1].lines[0].get_label(), 'CUBIC (PDF approx.)')
                self.assertTrue(all(line.get_linestyle() == '--'
                                    for ax in axes for line in ax.lines))
                measured = {(key, metric) for key in ('cubic', 'bbr3')
                            for metric in ('goodput', 'srtt', 'avg_rtt')}
                self.assertEqual(draw_pdf_references(axes, directory, measured), {})
            finally:
                plt.close(fig)

    @unittest.skipUnless(importlib.util.find_spec('fitz'), 'Recovery requires PyMuPDF')
    def test_vector_round_trip_preserves_known_cdf_coordinates(self):
        import fitz

        x = np.array([8, 12, 18, 27, 35, 46, 55, 67])
        pct = np.arange(1, 9) * 12.5
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'known_cdf.pdf'
            with plt.rc_context({'text.usetex': False}):
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.plot(x, pct, color='#00B945')
                ax.grid(True)
                fig.savefig(path, bbox_inches='tight')
                plt.close(fig)
            with fitz.open(path) as doc:
                rect, drawings = _axes(doc[0])[0]
                xm, ym = _axis_maps(doc[0], rect, drawings)
                points = _curve(drawings, '#00B945')
                np.testing.assert_allclose(np.polyval(xm, points[:, 0]), x, atol=.001)
                np.testing.assert_allclose(np.polyval(ym, points[:, 1]), pct, atol=.001)


if __name__ == '__main__':
    unittest.main()
