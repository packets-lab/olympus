import unittest

from olympus.common.bench_utils import (
    _plot_group_data_folders,
    _specific_plot_keys,
)


class BenchmarkPlotGroupTest(unittest.TestCase):
    def test_plot_group_preserves_order_and_deduplicates(self):
        cfg = {
            'plot_groups': {
                'ablation': {
                    'description': 'comparison',
                    'data_folders': ['local-h', 'global-h', 'local-h'],
                },
            },
        }

        self.assertEqual(_plot_group_data_folders(cfg, 'ablation'), [
            'local-h', 'global-h'])

    def test_specific_plots_can_reference_a_named_group(self):
        cfg = {
            'plot_groups': {'ablation': ['Local H', 'Global H']},
            'specific_plots': 'ablation',
        }

        self.assertEqual(
            _specific_plot_keys(cfg), {'Local_H', 'Global_H'})

    def test_specific_plots_can_extend_a_named_group(self):
        cfg = {
            'plot_groups': {'ablation': ['local-h', 'global-h']},
            'specific_plots': {
                'group': 'ablation',
                'data_folders': ['cubic'],
            },
        }

        self.assertEqual(
            _specific_plot_keys(cfg), {'local-h', 'global-h', 'cubic'})

    def test_unknown_plot_group_is_actionable(self):
        with self.assertRaisesRegex(ValueError, 'available: ablation'):
            _plot_group_data_folders(
                {'plot_groups': {'ablation': []}}, 'missing')
