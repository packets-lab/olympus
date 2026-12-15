import unittest
from pathlib import Path

from benchmarks import run_all
from benchmarks import common


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'olympus' / 'configs' / 'benchmarks' / 'efficiency' / 'config.yaml'


class EfficiencyBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.cfg = common._load_config(str(CONFIG))
        self.bench = common._bench_cfg(self.cfg)

    def test_uses_shared_top_level_approaches(self):
        self.assertTrue(self.cfg.get('approaches'))
        self.assertIn(
            'cubic',
            {item.get('data_folder') for item in self.cfg['approaches']})

    def test_matrix_and_flow_plan_match_sample_experiment(self):
        self.assertEqual(self.bench['bandwidth_mbps'], 100)
        self.assertEqual(self.bench['rtt_ms_values'], [10, 100])
        self.assertEqual(self.bench['efficiency']['bdp_multipliers'], [1])
        self.assertEqual(len(common._cases(self.bench, 'efficiency')), 10)
        self.assertEqual(common._flow_plan(self.bench, 'efficiency'), [
            {'flow': 1, 'start': 0.0, 'duration': 125.0, 'end': 125.0},
            {'flow': 2, 'start': 25.0, 'duration': 125.0, 'end': 150.0},
            {'flow': 3, 'start': 50.0, 'duration': 125.0, 'end': 175.0},
            {'flow': 4, 'start': 75.0, 'duration': 125.0, 'end': 200.0},
        ])

    def test_registered_with_run_all(self):
        specs = {name: (runner, config)
                 for name, runner, config in run_all.BENCHMARKS}
        self.assertIn('efficiency', specs)
        self.assertEqual(specs['efficiency'][1], CONFIG)


if __name__ == '__main__':
    unittest.main()
