import csv
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import matplotlib.pyplot as plt
import yaml

from benchmarks.bandwidth import plot
from benchmarks import common, paper_style


CONFIG = Path(__file__).resolve().parents[2] / 'olympus/configs/benchmarks/bandwidth/config.yaml'
BANDWIDTHS = list(range(10, 101, 10)) + [200, 300, 400, 500, 1000, 2000, 5000]


class BandwidthBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.bench = common._bench_cfg(common._load_config(str(CONFIG)))

    def test_matrix_has_five_repetitions_at_each_bandwidth_and_queue(self):
        cases = common._cases(self.bench, 'bandwidth')
        self.assertEqual(len(cases), 85)
        self.assertEqual(sorted({case['bandwidth_mbps'] for case in cases}), BANDWIDTHS)
        self.assertEqual({case['rtt'] for case in cases}, {40})
        self.assertEqual({case['qmult'] for case in cases}, {1})
        for queue in (1,):
            for bandwidth in BANDWIDTHS:
                self.assertEqual([case['run'] for case in cases
                                  if case['bandwidth_mbps'] == bandwidth
                                  and case['qmult'] == queue], [1, 2, 3, 4, 5])
        self.assertEqual(len({common._case_key(case) for case in cases}), 85)
        self.assertEqual(len({case['seed'] for case in cases}), 85)

    def test_flow_schedule_and_scoring_match_fairness_suites(self):
        for config_name in ('config.yaml', 'config_stochastic.yaml'):
            with self.subTest(config=config_name):
                bandwidth = common._bench_cfg(common._load_config(
                    str(CONFIG.with_name(config_name))))
                self.assertEqual(common._flow_plan(bandwidth, 'bandwidth'), [
                    {'flow': 1, 'start': 0, 'duration': 200, 'end': 200},
                    {'flow': 2, 'start': 50, 'duration': 150, 'end': 200},
                ])
                self.assertEqual(bandwidth['score_window_s'], 100)
                for suite in ('inter', 'intra'):
                    fairness = common._bench_cfg(common._load_config(
                        str(CONFIG.parents[1] / suite / config_name)))
                    for field in ('duration_s', 'first_flow_start_s',
                                  'second_flow_start_s', 'score_window_s'):
                        self.assertEqual(bandwidth[field], fairness[field])

    def test_different_bandwidths_have_different_resume_keys(self):
        row = {'suite': 'bandwidth', 'bdp_multiplier': 1,
               'rtt_ms': 40, 'run': 1, 'bandwidth_mbps': 10}
        self.assertNotEqual(common._trial_key(row),
                            common._trial_key(dict(row, bandwidth_mbps=5000)))
        legacy = dict(row, suite='intra_rtt')
        self.assertEqual(common._trial_key(legacy), ('intra_rtt', 1, 40, 1))
        malformed = dict(row)
        malformed.pop('bandwidth_mbps')
        self.assertEqual(common._trial_key(malformed), ())

    def test_actual_link_and_queue_use_each_cases_bandwidth(self):
        approach = {'_label': 'cubic', 'kind': 'kernel', 'kernel_cc': 'cubic'}
        cases = [case for case in common._cases(self.bench, 'bandwidth')
                 if case['qmult'] == 1]
        with mock.patch.object(common.runtime, 'run_kernel_trial',
                               return_value=([], {}, '')) as run_trial:
            rows = [common._run_trial(0, approach, self.bench, {}, '', '', '',
                                      case, '/tmp/bandwidth-test', '/tmp/flow_plan.csv')
                    for case in (cases[0], cases[-1])]
        for bandwidth, call, row in zip((10, 5000), run_trial.call_args_list, rows):
            self.assertEqual(call.args[1]['bandwidth_mbps'], bandwidth)
            self.assertEqual(call.args[-1], [40, 40])
            self.assertEqual(call.args[6], common._queue_bytes(bandwidth, 40, 1))
            self.assertEqual(row['bandwidth_mbps'], bandwidth)
        self.assertAlmostEqual(rows[1]['queue_bytes'] / rows[0]['queue_bytes'],
                               500, delta=.01)
        # A per-trial setting must not modify the shared parent configuration.
        self.assertEqual(self.bench['bandwidth_mbps'], 100)

    def test_summary_separates_bandwidths_and_uses_between_run_std(self):
        rows = []
        for bandwidth, means in ((10, [.6, .7, .8, .9, 1.0]),
                                 (500, [.2, .2, .2, .2, .2])):
            for run, mean in enumerate(means, 1):
                rows.append({
                    'suite': 'bandwidth', 'approach': 'agent',
                    'rtt_ms': 40, 'bdp_multiplier': 1, 'run': run,
                    'bandwidth_mbps': bandwidth, 'error': '',
                    'goodput_ratio_total_samples': 45,
                    'goodput_ratio_total_sum': 45 * mean,
                    'goodput_ratio_total_sumsq': 45 * mean * mean,
                    'goodput_ratio_total_mean': mean,
                })
        summary = common._summaries(rows, self.bench)
        self.assertEqual(len(summary), 2)
        by_bw = {row['bandwidth_mbps']: row for row in summary}
        self.assertAlmostEqual(by_bw[10]['goodput_ratio_total_mean'], .8)
        self.assertAlmostEqual(by_bw[10]['goodput_ratio_total_std'], math.sqrt(.025))
        self.assertAlmostEqual(by_bw[500]['goodput_ratio_total_mean'], .2)
        self.assertAlmostEqual(by_bw[500]['goodput_ratio_total_std'], 0)
        self.assertEqual(by_bw[10]['runs_completed'], 5)

    def test_tcp_buffers_cover_the_highest_bandwidth(self):
        with mock.patch.object(common, '_read_sysctl', return_value='old'), \
                mock.patch.object(common, '_set_sysctl') as set_value:
            common._configure_tcp_buffers(self.bench, 'bandwidth')
        bdp = 5000 * (2 ** 20) * .04 / 8
        maximum = int(22 * (bdp + common._queue_bytes(5000, 40, 1)))
        self.assertEqual(set_value.call_args_list, [
            mock.call('net.ipv4.tcp_rmem', f'10240 87380 {maximum}'),
            mock.call('net.ipv4.tcp_wmem', f'10240 87380 {maximum}'),
        ])

    def test_plot_exports_full_and_latest_views_with_astraea(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {
                'output_root': 'data', 'benchmark': self.bench,
                'latest_model_plots': True, 'latest_model_baselines': ['astraea'],
                'approaches': [
                    {'data_folder': 'model_20261020-163347', 'plot_label': 'Olympus'},
                    {'data_folder': 'astraea', 'plot_label': 'Astraea'}],
            }
            path = root / 'config.yaml'
            path.write_text(yaml.safe_dump(config))
            (root / 'data').mkdir()
            with (root / 'data/summary.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=common.SUMMARY_FIELDS)
                writer.writeheader()
                for approach in ('model_20261020-163347', 'astraea'):
                    for queue in (1,):
                        for bandwidth in (10, 5000):
                            writer.writerow({
                                'suite': 'bandwidth', 'approach': approach,
                                'bandwidth_mbps': bandwidth, 'rtt_ms': 40,
                                'bdp_multiplier': queue,
                                'runs_completed': 5, 'runs_expected': 5,
                                'goodput_ratio_total_mean': .9,
                                'goodput_ratio_total_std': .03,
                                'mean_total_goodput_mbps': .8 * bandwidth,
                            })
            with plt.rc_context({'text.usetex': False}), \
                    mock.patch.object(paper_style, 'use_science'):
                self.assertEqual(plot.plot_from_config(str(path)), 0)
            for subdir in ('', 'latest'):
                for queue in (1,):
                    self.assertTrue((root / 'data/figures' / subdir /
                                     f'goodput_ratio_bandwidth_qmult{queue:g}.pdf').is_file())
                    self.assertFalse((root / 'data/figures' / subdir /
                                      f'goodput_ratio_bandwidth_qmult{queue:g}.png').exists())


if __name__ == '__main__':
    unittest.main()
