import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

from benchmarks import run_all
from olympus.common import bench_utils


class KernelBenchmarkTest(unittest.TestCase):
    def test_kernel_approach_needs_only_kernel_cc(self):
        bench_utils._validate_approach({
            'kind': 'kernel',
            'kernel_cc': 'cubic',
        })

    def test_run_all_selects_kernel_approaches(self):
        self.assertEqual(run_all._approaches(['cubic']), ['cubic'])
        self.assertIn('bbr3', run_all._approaches())

    def test_configured_kernel_ccs_are_unique(self):
        with open(run_all.APPROACHES_CONFIG) as handle:
            cfg = yaml.safe_load(handle) or {}
        kernel_ccs = [
            item['kernel_cc']
            for item in cfg.get('approaches', [])
            if item.get('kind') == 'kernel'
        ]
        self.assertIn('cubic', kernel_ccs)
        self.assertIn('bbr', kernel_ccs)
        self.assertEqual(len(kernel_ccs), len(set(kernel_ccs)))

    def test_available_kernel_cc_does_not_run_modprobe(self):
        approach = {'kind': 'kernel', 'kernel_cc': 'cubic'}
        with mock.patch.object(
                bench_utils, '_available_kernel_ccs',
                return_value={'cubic'}), mock.patch.object(
                    bench_utils.subprocess, 'run') as run:
            bench_utils._ensure_kernel_cc_available(approach)
        run.assert_not_called()

    def test_iperf_parser_uses_positive_sender_summary_after_zero_receiver(self):
        data = {
            'intervals': [{
                'sum': {
                    'end': 1.0,
                    'bits_per_second': 40_000_000,
                },
            }],
            'end': {
                'sum_received': {'bits_per_second': 0},
                'sum_sent': {'bits_per_second': 42_000_000},
            },
            'error': 'interrupt - the client has terminated',
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'iperf.json')
            with open(path, 'w') as handle:
                json.dump(data, handle)
            parsed = bench_utils._parse_iperf_json(path)
        self.assertEqual(parsed['goodput_mbps'], 42.0)


class SustainedUnderutilizationTest(unittest.TestCase):
    @staticmethod
    def _series(totals, active=None):
        totals = np.asarray(totals, dtype=float)
        return {
            'time': np.arange(1, totals.size + 1, dtype=float),
            'total': totals,
            'active_count': np.asarray(
                active if active is not None else np.ones(totals.size),
                dtype=float),
        }

    def test_requires_strictly_more_than_five_seconds(self):
        five_seconds = bench_utils._sustained_underutilization_metrics(
            self._series([70] * 5 + [100]), 100,
            threshold_ratio=0.70, min_duration_s=5.0)
        six_seconds = bench_utils._sustained_underutilization_metrics(
            self._series([70] * 6 + [100]), 100,
            threshold_ratio=0.70, min_duration_s=5.0)

        self.assertEqual(five_seconds['underutilization_detected'], 0)
        self.assertEqual(five_seconds['max_underutilization_duration_s'], 5.0)
        self.assertEqual(six_seconds['underutilization_detected'], 1)
        self.assertEqual(six_seconds['max_underutilization_duration_s'], 6.0)

    def test_interruption_breaks_the_underutilized_interval(self):
        metrics = bench_utils._sustained_underutilization_metrics(
            self._series([60] * 4 + [90] + [60] * 4), 100,
            threshold_ratio=0.70, min_duration_s=5.0)

        self.assertEqual(metrics['underutilization_detected'], 0)
        self.assertEqual(metrics['max_underutilization_duration_s'], 4.0)

    def test_checks_solo_and_shared_active_phases(self):
        metrics = bench_utils._sustained_underutilization_metrics(
            self._series([60] * 6 + [100] * 4, active=[1] * 6 + [2] * 4),
            100, threshold_ratio=0.70, min_duration_s=5.0)

        self.assertEqual(metrics['underutilization_detected'], 1)
        self.assertEqual(metrics['underutilization_samples'], 10)

    def test_ignores_initial_episode_warmup(self):
        warmup_only = bench_utils._sustained_underutilization_metrics(
            self._series([60] * 10 + [100] * 6), 100,
            threshold_ratio=0.70, min_duration_s=5.0,
            ignore_first_s=10.0)
        after_warmup = bench_utils._sustained_underutilization_metrics(
            self._series([100] * 10 + [60] * 6), 100,
            threshold_ratio=0.70, min_duration_s=5.0,
            ignore_first_s=10.0)

        self.assertEqual(warmup_only['underutilization_detected'], 0)
        self.assertEqual(warmup_only['max_underutilization_duration_s'], 0.0)
        self.assertEqual(after_warmup['underutilization_detected'], 1)
        self.assertEqual(after_warmup['max_underutilization_duration_s'], 6.0)


if __name__ == '__main__':
    unittest.main()
