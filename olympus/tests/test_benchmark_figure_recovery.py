"""Check the PDF extraction against the independently stored aggregates."""
import csv
import unittest
from pathlib import Path

from tools.extract_benchmark_figures import FIGURES, recover

ROOT = Path(__file__).resolve().parents[2]


class BenchmarkFigureRecoveryTest(unittest.TestCase):
    def test_existing_simulation_aggregates_match_recovered_points(self):
        fairness, efficiency = recover(FIGURES / 'paper_figure_sim.pdf')
        fair = {(panel, name, rtt): (mean, std)
                for panel, name, rtt, mean, std in fairness}
        eff = {(name, rtt): (delay, throughput)
               for name, rtt, delay, throughput in efficiency}
        self.assertEqual(len(fair), 120)
        self.assertEqual(len(eff), 12)
        source = ROOT / 'data_published/benchmarks/astraea_sim_points.csv'
        with source.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 22)
        for row in rows:
            rtt = int(float(row['rtt_ms']))
            if row['panel'] in ('intra_rtt', 'inter_rtt'):
                actual = fair[(row['panel'], 'astraea-olympus-sim', rtt)]
                expected = (float(row['y_value']), float(row['y_err']))
            else:
                actual = eff[('astraea-olympus-sim', rtt)]
                expected = (float(row['x_value']), float(row['y_value']))
            for got, want in zip(actual, expected):
                self.assertAlmostEqual(got, want, delta=0.000002)

    def test_original_comparison_has_five_approaches(self):
        fairness, efficiency = recover(FIGURES / 'paper_figure.pdf')
        self.assertEqual(len(fairness), 100)
        self.assertEqual(len(efficiency), 10)
