import csv
import json
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import yaml

from benchmarks import run_all
from benchmarks import aggregate_plots
from benchmarks.plot_views import latest_model_key, plot_views, save_plot_view
from benchmarks.responsiveness import benchmark as responsiveness
from benchmarks import common, runtime
from olympus.common import bench_utils
from olympus import orchestrator
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / 'olympus' / 'configs' / 'benchmarks'
RESULTS = ROOT / 'benchmarks'
RTTS = list(range(10, 201, 10))
QUEUES = [1]
# Staggered suite -> its folder under benchmarks.
STAGGERED_DIRS = {
    'three_flow': 'intra/three_flow', 'four_flow': 'intra/four_flow',
    'five_flow': 'intra/five_flow', 'inter_five_flow': 'inter/five_flow',
    'inter_five_flow_inverse': 'inter/five_flow_inverse',
}


class SweepConfigTest(unittest.TestCase):

    def test_registry_and_selection(self):
        registry = yaml.safe_load((BENCHMARKS / 'config.yaml').read_text())
        entries = registry['approaches']
        self.assertTrue(set(registry['profiles']['sweep']) <= {item['data_folder'] for item in entries})
        self.assertEqual(set(registry['profiles']['sweep']),
                         {'ma_dreamer_general', 'cubic', 'bbr3', 'astraea'})
        self.assertEqual(run_all._approaches(['cubic']), ['cubic'])

    def test_responsiveness_prefers_configured_approach_colors(self):
        colors = responsiveness.base._approach_color_map(
            [{'approach': 'astraea'}, {'approach': 'cubic'}],
            {'astraea': '#00B945', 'cubic': '#0C5DA5'},
        )
        self.assertEqual(colors['astraea'], '#00B945')
        self.assertEqual(colors['cubic'], '#0C5DA5')

    def test_inter_and_intra_matrices(self):
        for suite in ('inter', 'intra'):
            cfg = common._load_config(str(BENCHMARKS / suite / 'config.yaml'))
            bench = common._bench_cfg(cfg)
            self.assertEqual(bench['rtt_ms_values'], RTTS)
            self.assertEqual(bench[f'{suite}_rtt']['bdp_multipliers'], QUEUES)
            self.assertEqual(len(common._cases(bench, f'{suite}_rtt')), 100)
        inter = common._bench_cfg(common._load_config(
            str(BENCHMARKS / 'inter' / 'config.yaml')))
        self.assertEqual(inter['inter_rtt']['fixed_flow_rtt_ms'], 10)

    def test_efficiency_matrix(self):
        cfg = common._load_config(str(BENCHMARKS / 'efficiency' / 'config.yaml'))
        bench = common._bench_cfg(cfg)
        self.assertEqual(bench['bandwidth_mbps'], 100)
        self.assertEqual(bench['rtt_ms_values'], [10, 100])
        self.assertEqual(bench['efficiency']['bdp_multipliers'], QUEUES)
        self.assertEqual(len(common._cases(bench, 'efficiency')), 10)

    def test_benchmark_configs_reject_other_queue_depths(self):
        for suite in ('inter_rtt', 'intra_rtt', 'efficiency', 'bandwidth',
                      'three_flow', 'four_flow', 'five_flow'):
            with self.subTest(suite=suite), self.assertRaisesRegex(ValueError, '1 BDP'):
                common._bench_cfg({'benchmark': {suite: {'bdp_multipliers': [2]}}})
        with self.assertRaisesRegex(ValueError, '1 BDP'):
            responsiveness.base._benchmark_cfg({'benchmark': {'bdp_mult': 2}})

    def test_efficiency_summary_keeps_aggregate_metrics(self):
        bench = {'runs_per_cell': 2}
        rows = [{
            'suite': 'efficiency', 'approach': 'agent',
            'plot_label': 'Agent', 'bdp_multiplier': 1, 'rtt_ms': 10,
            'goodput_ratio_total_samples': 10,
            'goodput_ratio_total_sum': 9,
            'goodput_ratio_total_sumsq': 8.2,
            'mean_jain_fairness': 0.98,
            'mean_total_goodput_mbps': 95,
            'norm_throughput_mean': value,
            'norm_delay_mean': 1.5 + value,
            'retr_mbps_mean': 0.1 + value,
            'error': '',
        } for value in (0.8, 1.0)]
        summary = common._summaries(rows, bench)[0]
        self.assertAlmostEqual(summary['norm_throughput_mean'], 0.9)
        self.assertAlmostEqual(summary['norm_delay_mean'], 2.4)
        self.assertAlmostEqual(summary['retr_mbps_mean'], 1.0)

    def test_responsiveness_uses_discrete_rtts_and_one_bdp(self):
        cfg, queues, _ = responsiveness._resolved_config(
            str(BENCHMARKS / 'responsiveness' / 'config.yaml'))
        self.assertEqual(cfg['benchmark']['rtt_ms_values'], RTTS)
        self.assertEqual(queues, QUEUES)
        schedule = responsiveness._sample_schedule(1, cfg['benchmark'])
        self.assertTrue({row['delay'] for row in schedule['rows']} <= set(RTTS))

    def test_run_all_registers_eleven_suites(self):
        self.assertEqual(
            [name for name, _, _ in run_all.BENCHMARKS],
            ['inter-rtt', 'intra-rtt', 'efficiency', 'responsiveness',
             'bandwidth', 'responsiveness-loss', 'three-flow', 'four-flow',
             'five-flow', 'inter-five-flow', 'inter-five-flow-inverse'],
        )

    def _run_all_configs(self, *flags):
        seen = []

        def fake_run(spec, *args):
            seen.append(spec[2])
            return 0

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(run_all, '_run', side_effect=fake_run), \
                mock.patch.object(run_all, '_print'), \
                mock.patch.object(run_all, 'LOG_DIR', Path(tmp)):
            self.assertEqual(
                run_all.main(['--dry-run', '--approach', 'astraea', *flags]), 0)
        return seen

    def test_run_all_defaults_to_stochastic_configs(self):
        for flags in ((), ('--stochastic',)):
            configs = self._run_all_configs(*flags)
            self.assertEqual(len(configs), len(run_all.BENCHMARKS))
            self.assertEqual({path.name for path in configs},
                             {'config_stochastic.yaml'})
        self.assertEqual({path.name for path in self._run_all_configs('--deterministic')},
                         {'config.yaml'})
        with mock.patch('sys.stderr'), self.assertRaises(SystemExit):
            run_all._parse_args(['--stochastic', '--deterministic'])

    def test_suite_entry_points_default_to_stochastic_configs(self):
        import importlib
        from benchmarks.responsiveness import runner
        for name in ('inter', 'intra', 'efficiency', 'bandwidth',
                     'intra.three_flow', 'intra.four_flow', 'intra.five_flow',
                     'inter.five_flow', 'inter.five_flow_inverse'):
            module = importlib.import_module(f'benchmarks.{name}.benchmark')
            with mock.patch.object(module, 'run', return_value=0) as run:
                module.main([])
            self.assertEqual(Path(run.call_args[0][0]).name,
                             'config_stochastic.yaml', name)
        self.assertEqual(Path(responsiveness._parse_args([]).config).name,
                         'config_stochastic.yaml')
        self.assertEqual(Path(runner._DEFAULT_CONFIG).name, 'config_stochastic.yaml')

    def test_results_folders_come_from_suite_configs(self):
        from benchmarks.suite_paths import output_root
        self.assertEqual(output_root('intra'), RESULTS / 'intra' / 'two_flow')
        self.assertEqual(output_root('inter'), RESULTS / 'inter' / 'two_flow')
        self.assertEqual(output_root('intra', stochastic=False),
                         RESULTS / 'intra' / 'data')
        self.assertEqual(output_root('intra/three_flow'),
                         RESULTS / 'intra' / 'three_flow' / 'data_stochastic')
        for name, _, config in run_all.BENCHMARKS:
            suite = str(config.parent.relative_to(BENCHMARKS))
            self.assertTrue(config.with_name('config_stochastic.yaml').exists(), name)
            # Neither run may resume over the other's trials.
            self.assertNotEqual(output_root(suite), output_root(suite, False), name)

    def _responsiveness_benches(self, variant):
        lossy, _, _ = responsiveness._resolved_config(
            str(BENCHMARKS / 'responsiveness_loss' / variant))
        loss_free, _, _ = responsiveness._resolved_config(
            str(BENCHMARKS / 'responsiveness' / variant))
        return (responsiveness.base._benchmark_cfg(lossy),
                responsiveness.base._benchmark_cfg(loss_free))

    def test_loss_suite_replays_loss_free_traces_with_uniform_loss(self):
        for variant in ('config.yaml', 'config_stochastic.yaml'):
            lossy, loss_free = self._responsiveness_benches(variant)
            losses = []
            for run in range(1, int(loss_free['runs']) + 1):
                with self.subTest(variant=variant, run=run):
                    a = responsiveness._sample_schedule(run, lossy)
                    b = responsiveness._sample_schedule(run, loss_free)
                    self.assertEqual(a['seed'], b['seed'])
                    self.assertEqual(
                        [(r['t'], r['bw'], r['delay']) for r in a['rows']],
                        [(r['t'], r['bw'], r['delay']) for r in b['rows']])
                    self.assertFalse(any('loss' in r for r in b['rows']))
                    self.assertEqual(a['initial']['loss'], a['rows'][0]['loss'])
                    losses += [r['loss'] for r in a['rows']]
            self.assertTrue(all(0.0 <= value <= 5.0 for value in losses))
            self.assertLess(min(losses), 0.5)
            self.assertGreater(max(losses), 4.5)

    def test_loss_suite_configs_differ_only_by_loss(self):
        for variant in ('config.yaml', 'config_stochastic.yaml'):
            with self.subTest(variant=variant):
                lossy, loss_free = self._responsiveness_benches(variant)
                for key in ('name', 'loss_pct_range', 'loss_seed_offset'):
                    lossy.pop(key, None)
                    loss_free.pop(key, None)
                self.assertEqual(lossy, loss_free)

    def test_mininet_link_changes_carry_loss(self):
        from olympus.environments.mininet import env as mininet_env

        class Node:
            def __init__(self):
                self.commands = []

            def cmd(self, command):
                self.commands.append(command)

        env = mininet_env.MininetEnv(bw=27, delay=190, loss=0.917)
        s1, s2 = Node(), Node()
        env._s1s2_intfs = lambda: (s1, 's1-eth', s2, 's2-eth')
        env._s2s3_intfs = lambda: (s2, 's2-eth', Node(), 's3-eth')
        mininet_env._configure_link(s1, 's1-eth', delay=env.delay, loss=env.loss)
        env.change_link(bw=18, delay=90, loss=2.911)
        env.change_link(bw=18, delay=90, loss=0.0)
        self.assertIn('netem delay 190ms limit 100000 loss 0.917%', s1.commands[0])
        self.assertIn('netem delay 90ms limit 100000 loss 2.911%', s1.commands[1])
        # A zero rate re-issues netem without a loss term, which clears it.
        self.assertTrue(s1.commands[2].endswith('netem delay 90ms limit 100000'))

    def test_episode_env_receives_initial_loss(self):
        with mock.patch.object(orchestrator, 'make_env') as make_env:
            for loss, expected in ((1.25, 1.25), (None, None)):
                orchestrator._make_episode_env(
                    {}, {'bw': 27, 'delay': 190, 'loss': loss}, n_flows=1,
                    duration=300, cport=33000, instance_id=0, episode=1,
                    episodes_dir='/tmp', link_context_path='/tmp/ctx.json',
                    unique_cports=False, per_flow_delays=None)
                self.assertEqual(make_env.call_args.kwargs.get('loss'), expected)

    def test_schedule_csv_records_loss_column(self):
        lossy, _ = self._responsiveness_benches('config_stochastic.yaml')
        schedule = responsiveness._sample_schedule(1, lossy)
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = bench_utils._write_schedule(tmp, schedule, lossy)
            with open(path, newline='') as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(float(rows[1]['loss']), schedule['rows'][1]['loss'])

    def test_staggered_suites_have_disjoint_seeds_and_ports(self):
        self.assertEqual(set(STAGGERED_DIRS), set(common.STAGGERED_SUITES))
        seeds, ports = {}, {}
        for suite, folder in STAGGERED_DIRS.items():
            cfg = common._load_config(str(BENCHMARKS / folder / 'config_stochastic.yaml'))
            bench = common._bench_cfg(cfg)
            seeds[suite] = {case['seed'] for case in common._cases(bench, suite)}
            ports[suite] = int(bench['kernel_cport_base'])
        # Each suite draws its own seeds and listens on its own port range
        # (cport_base + 100 per parallel instance).
        names = list(seeds)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(seeds[a] & seeds[b], (a, b))
                self.assertGreaterEqual(abs(ports[a] - ports[b]), 100 * 20, (a, b))

    def test_parallel_trials_never_exceed_twenty_flows(self):
        cap = bench_utils.parallel_trials
        self.assertEqual(cap({'n_parallel': 20}, 5, 100), 4)
        self.assertEqual(cap({'n_parallel': 20}, 3, 100), 6)
        self.assertEqual(cap({'n_parallel': 20}, 2, 100), 10)
        self.assertEqual(cap({'n_parallel': 30}, 1, 50), 20)
        self.assertEqual(cap({'n_parallel': 20}, 5, 2), 2)
        self.assertEqual(cap({'n_parallel': 2}, 1, 50), 2)
        self.assertEqual(cap({'n_parallel': 20, 'max_parallel_flows': 10}, 2, 50), 5)
        with self.assertRaisesRegex(ValueError, 'more than'):
            cap({'n_parallel': 20}, 21, 5)
        with self.assertRaisesRegex(ValueError, 'max_parallel_flows'):
            cap({'n_parallel': 20, 'max_parallel_flows': 40}, 2, 50)

    def test_every_sweep_config_runs_at_most_twenty_flows_at_once(self):
        suites = {
            'inter': 'inter_rtt', 'intra': 'intra_rtt', 'efficiency': 'efficiency',
            'bandwidth': 'bandwidth', **{folder: suite for suite, folder
                                         in STAGGERED_DIRS.items()},
        }
        for folder, suite in suites.items():
            for path in sorted((BENCHMARKS / folder).glob('config*.yaml')):
                with self.subTest(config=str(path.relative_to(BENCHMARKS))):
                    bench = common._bench_cfg(common._load_config(str(path)))
                    flows = len(common._flow_plan(bench, suite))
                    cases = len(common._cases(bench, suite))
                    self.assertLessEqual(bench['n_parallel'] * flows, 20)
                    self.assertLessEqual(
                        bench_utils.parallel_trials(bench, flows, cases) * flows, 20)
        for folder in ('responsiveness', 'responsiveness_loss'):
            for path in sorted((BENCHMARKS / folder).glob('config*.yaml')):
                with self.subTest(config=str(path.relative_to(BENCHMARKS))):
                    raw = yaml.safe_load(path.read_text())['benchmark']
                    self.assertLessEqual(
                        int(raw['n_parallel']) * int(raw.get('flows', 1)), 20)

    def test_dry_run_reports_twenty_live_flows_for_five_flow_trials(self):
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(common.run(
                str(BENCHMARKS / 'intra' / 'five_flow' / 'config_stochastic.yaml'),
                'five_flow', lambda _: 0, ['--dry-run', '--approach', 'astraea']), 0)
        self.assertIn('4 trials at once, 5 flows each (20 flows live)', out.getvalue())

    def test_inter_five_flow_suites_sweep_the_shortest_rtt(self):
        plans = {}
        for suite in common.RTT_OFFSET_SUITES:
            for name in ('config.yaml', 'config_stochastic.yaml'):
                with self.subTest(suite=suite, config=name):
                    cfg = common._load_config(str(BENCHMARKS / STAGGERED_DIRS[suite] / name))
                    bench = common._bench_cfg(cfg)
                    cases = common._cases(bench, suite)
                    # Ten cells keyed by the shortest flow RTT, 5 runs each.
                    self.assertEqual(len(cases), 50)
                    self.assertEqual(sorted({case['rtt'] for case in cases}),
                                     [10.0 * i for i in range(1, 11)])
                    plan = common._flow_plan(bench, suite)
                    self.assertEqual([(p['start'], p['end']) for p in plan],
                                     [(20.0 * i, 200.0) for i in range(5)])
                    self.assertEqual(bench['score_window_s'], 100)
                    self.assertEqual(cfg['benchmark']['deterministic_inference'],
                                     name == 'config.yaml')
                    self.assertIn('flow_goodput_mbps', common._fields(suite))
            plans[suite] = common._flow_rtts(suite, 30, bench, 5)
        self.assertEqual(plans['inter_five_flow'], [30.0, 50.0, 70.0, 90.0, 110.0])
        # The same flows, joined in reverse.
        self.assertEqual(plans['inter_five_flow_inverse'],
                         [110.0, 90.0, 70.0, 50.0, 30.0])
        self.assertNotIn('flow_goodput_mbps', common._fields('five_flow'))
        for offsets in ([0, 20], [10, 20, 30, 40, 50]):
            with self.assertRaisesRegex(ValueError, 'flow_rtt_offsets_ms'):
                common._bench_cfg({'benchmark': {
                    'inter_five_flow': {'flow_rtt_offsets_ms': offsets}}})

    def test_inter_five_flow_queue_is_one_bdp_of_the_longest_flow(self):
        for suite in common.RTT_OFFSET_SUITES:
            with self.subTest(suite=suite), tempfile.TemporaryDirectory() as tmp:
                bench = common._bench_cfg(common._load_config(
                    str(BENCHMARKS / STAGGERED_DIRS[suite] / 'config_stochastic.yaml')))
                case = {'suite': suite, 'qmult': 1.0, 'rtt': 30.0, 'run': 1,
                        'seed': common._seed(suite, 1.0, 30.0, 1)}
                with mock.patch.object(runtime, 'run_kernel_trial',
                                       return_value=([], {}, 'stop')) as trial:
                    common._run_trial(0, {'kind': 'astraea', '_label': 'astraea'}, bench, {}, '', '', '',
                                      case, tmp, str(Path(tmp) / 'flows.csv'))
                args = trial.call_args.args
                self.assertEqual(args[6], common._queue_bytes(100, 110.0, 1.0))
                self.assertEqual(sorted(args[8]), [30.0, 50.0, 70.0, 90.0, 110.0])

    def test_per_flow_stats_follow_join_order(self):
        bench = {'duration_s': 200, 'score_window_s': 100, 'bandwidth_mbps': 100}
        plan = common._flow_plan(common._bench_cfg({'benchmark': bench}),
                                 'inter_five_flow_inverse')
        rtts = [100.0, 80.0, 60.0, 40.0, 20.0]
        times = [float(t) for t in range(200)]
        # Before the window every flow sends 5 Mbps, which must not count.
        flows = [{'flow': i + 1, 'start': p['start'], 'end': p['end'], 't': times,
                  'thr': [10.0 * (i + 1) if t >= 100 else 5.0 for t in times]}
                 for i, p in enumerate(plan)]
        traces = [{'flow': i + 1, 't': np.asarray(times),
                   'iperf_rtt': np.full(200, rtts[i] * (1.5 if i == 4 else 1.0))}
                  for i in range(5)]
        with mock.patch.object(runtime, 'iperf_rtt_flows', return_value=traces):
            stats = runtime.per_flow_stats(flows, plan, rtts, '/unused', bench)
        self.assertEqual(stats['flow_rtts_ms'], '100;80;60;40;20')
        self.assertEqual(stats['flow_start_s'], '0;20;40;60;80')
        self.assertEqual(stats['flow_goodput_mbps'], '10;20;30;40;50')
        self.assertEqual(stats['flow_delay_ratio'], '1;1;1;1;1.5')

    def test_inter_five_flow_plots_per_rtt_and_compare_join_orders(self):
        from benchmarks import staggered_plot
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, suite in (('five_flow', 'inter_five_flow'),
                                  ('five_flow_inverse', 'inter_five_flow_inverse')):
                cfg = yaml.safe_load(
                    (BENCHMARKS / 'inter' / folder / 'config_stochastic.yaml').read_text())
                cfg['approaches_config'] = str(BENCHMARKS / 'config.yaml')
                cfg['output_root'] = 'data_stochastic'
                (root / folder / 'data_stochastic').mkdir(parents=True)
                (root / folder / 'config_stochastic.yaml').write_text(yaml.safe_dump(cfg))
                rows = [{
                    'suite': suite, 'approach': 'astraea', 'plot_label': 'Astraea',
                    'bandwidth_mbps': 100, 'rtt_ms': rtt, 'bdp_multiplier': 1,
                    'run': run, 'error': '', 'mean_total_goodput_mbps': 95,
                    'goodput_ratio_total_samples': 100,
                    'goodput_ratio_total_sum': 60, 'goodput_ratio_total_sumsq': 40,
                    'one_minus_r_fair_mean': 0.9, 'r_fair_mean': 0.1,
                    'delay_ratio_mean': 2.0,
                } for rtt in (10, 20) for run in (1, 2)]
                common._write_rows(str(root / folder / 'data_stochastic' / 'metrics.csv'),
                                   common._fields(suite), rows)
            with mock.patch('benchmarks.paper_style.use_science'):
                self.assertEqual(staggered_plot.plot_from_config(
                    str(root / 'five_flow_inverse' / 'config_stochastic.yaml'),
                    'inter_five_flow_inverse'), 0)
            figures = root / 'five_flow_inverse' / 'data_stochastic' / 'figures'
            self.assertEqual(
                sorted(path.name for path in figures.glob('*.pdf')),
                sorted(f'{metric}_{name}_1.pdf'
                       for metric in ('goodput_ratio', 'one_minus_r_fair',
                                      'norm_goodput', 'delay_ratio')
                       for name in ('inter_five_flow_inverse', 'join_order')))
        bench = common._bench_cfg({'benchmark': {}})
        self.assertEqual(staggered_plot._order_label(bench['inter_five_flow']),
                         'Shortest RTT joins first')
        self.assertEqual(staggered_plot._order_label(bench['inter_five_flow_inverse']),
                         'Longest RTT joins first')
        self.assertEqual(staggered_plot._xlabel(bench['inter_five_flow_inverse']),
                         'Shortest flow RTT (ms); the other flows +20, +40, +60, +80 ms')
        self.assertEqual(staggered_plot._xlabel(bench['five_flow']), 'RTT (ms)')

    def test_intra_staggered_matrices_stagger_n_same_rtt_flows(self):
        for suite, n in common.STAGGERED_SUITES.items():
            if suite in common.RTT_OFFSET_SUITES:
                continue
            for name in ('config.yaml', 'config_stochastic.yaml'):
                with self.subTest(suite=suite, config=name):
                    cfg = common._load_config(str(BENCHMARKS / STAGGERED_DIRS[suite] / name))
                    bench = common._bench_cfg(cfg)
                    self.assertEqual(bench['rtt_ms_values'], RTTS)
                    self.assertEqual(bench['runs_per_cell'], 5)
                    self.assertEqual(bench['duration_s'], 200)
                    self.assertEqual(bench['score_window_s'], 100)
                    self.assertEqual(bench[suite]['flows'], n)
                    cases = common._cases(bench, suite)
                    self.assertEqual(len(cases), 100)
                    plan = common._flow_plan(bench, suite)
                    self.assertEqual([(p['start'], p['end']) for p in plan],
                                     [(20.0 * i, 200.0) for i in range(n)])
                    self.assertEqual(common._flow_rtts(suite, 70, bench, n),
                                     [70.0] * n)
                    self.assertEqual(cfg['benchmark']['deterministic_inference'],
                                     name == 'config.yaml')

    def test_staggered_plan_rejects_a_join_inside_the_score_window(self):
        bench = common._bench_cfg({'benchmark': {
            'duration_s': 200, 'score_window_s': 100,
            'five_flow': {'flow_stagger_s': 30}}})
        with self.assertRaisesRegex(ValueError, 'score window'):
            common._flow_plan(bench, 'five_flow')

    def test_staggered_plots_name_their_suite(self):
        from benchmarks import staggered_plot
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / 'config.yaml'
            config.write_text(yaml.safe_dump({
                'output_root': 'data', 'approaches': [{'name': 'agent'}],
                'benchmark': {'duration_s': 200, 'score_window_s': 100,
                              'bandwidth_mbps': 100}}))
            rows = [{
                'suite': 'five_flow', 'approach': 'agent', 'plot_label': 'Agent',
                'bandwidth_mbps': 100, 'bdp_multiplier': 1, 'rtt_ms': rtt,
                'run': run, 'error': '', 'mean_total_goodput_mbps': 95,
                'goodput_ratio_total_samples': 100,
                'goodput_ratio_total_sum': 80, 'goodput_ratio_total_sumsq': 65,
                'one_minus_r_fair_mean': 0.9, 'r_fair_mean': 0.1,
                'delay_ratio_mean': 1.2,
            } for rtt in (10, 20) for run in (1, 2)]
            output = root / 'data'
            output.mkdir()
            common._write_rows(str(output / 'metrics.csv'),
                               common._fields('five_flow'), rows)
            with mock.patch('benchmarks.paper_style.use_science'):
                self.assertEqual(
                    staggered_plot.plot_from_config(str(config), 'five_flow'), 0)
            self.assertEqual(
                sorted(path.name for path in (output / 'figures').glob('*.pdf')),
                ['delay_ratio_five_flow_1.pdf', 'goodput_ratio_five_flow_1.pdf',
                 'norm_goodput_five_flow_1.pdf',
                 'one_minus_r_fair_five_flow_1.pdf'])
            with self.assertRaises(ValueError):
                staggered_plot.plot_from_config(str(config), 'intra_rtt')

    def test_three_flow_r_fair_is_cv_over_n(self):
        bench = {'duration_s': 200, 'score_window_s': 100,
                 'bandwidth_mbps': 100}
        plan = common._flow_plan(common._bench_cfg({'benchmark': bench}),
                                 'three_flow')
        times = list(range(200))
        # Equal split outside the window must not count; inside it the
        # split is 60/30/10 Mbps every second.
        rates = [[60.0 if t >= 100 else 33.0 for t in times],
                 [30.0 if t >= 100 else 33.0 for t in times],
                 [10.0 if t >= 100 else 34.0 for t in times]]
        flows = [{'flow': i + 1, 'start': p['start'], 'end': p['end'],
                  't': [float(t) for t in times], 'thr': rates[i]}
                 for i, p in enumerate(plan)]
        stats = runtime.r_fair_stats(flows, plan, bench)
        x = [60.0, 30.0, 10.0]
        mean = sum(x) / 3
        cv = (sum((v - mean) ** 2 for v in x) / 3) ** 0.5 / mean
        self.assertAlmostEqual(stats['r_fair_mean'], cv / 3, places=6)
        self.assertAlmostEqual(stats['one_minus_r_fair_mean'], 1 - cv / 3,
                               places=6)
        self.assertEqual(stats['r_fair_samples'], 100)

    def test_three_flow_columns_stay_out_of_other_suites(self):
        self.assertNotIn('one_minus_r_fair_mean', common._fields('intra_rtt'))
        self.assertNotIn('one_minus_r_fair_mean',
                         common._summary_fields('intra_rtt'))
        for suite in common.STAGGERED_SUITES:
            self.assertIn('one_minus_r_fair_mean', common._fields(suite))
        self.assertNotIn('norm_goodput_mean', common._summary_fields('intra_rtt'))
        rows = [{
            'suite': 'three_flow', 'approach': 'agent', 'plot_label': 'Agent',
            'bandwidth_mbps': 100, 'bdp_multiplier': 1, 'rtt_ms': 10,
            'error': '', 'goodput_ratio_total_samples': 100,
            'goodput_ratio_total_sum': 80, 'goodput_ratio_total_sumsq': 65,
            'one_minus_r_fair_mean': value, 'r_fair_mean': 1 - value,
            'mean_total_goodput_mbps': 100 * value, 'delay_ratio_mean': 2 - value,
        } for value in (0.9, 0.8)]
        summary = common._summaries(rows, {'runs_per_cell': 5})[0]
        self.assertAlmostEqual(summary['one_minus_r_fair_mean'], 0.85)
        self.assertAlmostEqual(summary['one_minus_r_fair_std'], 0.0707107,
                               places=6)
        # Aggregate goodput over the link, and the delay ratio pooled over
        # all flows, are both averaged between runs.
        self.assertAlmostEqual(summary['norm_goodput_mean'], 0.85)
        self.assertAlmostEqual(summary['norm_goodput_std'], 0.0707107, places=6)
        self.assertAlmostEqual(summary['delay_ratio_mean'], 1.15)
        self.assertIn('norm_goodput_std', common._summary_fields('five_flow'))

    def test_run_all_progress_bar_tracks_runner_phases(self):
        bar = run_all._Bar('inter-rtt', 1, 4)
        bar.active = False
        self.assertTrue(bar.update_from_line('run=1 done (1/300)'))
        self.assertEqual((bar.completed, bar.total, bar.phase), (1, 300, 0))
        bar.update_from_line('run=300 done (300/300)')
        bar.update_from_line('run=1 done (1/300)')
        self.assertEqual((bar.completed, bar.total, bar.phase), (1, 300, 1))



class PaperRuntimeImplementationTest(unittest.TestCase):
    def test_bandwidth_options_reach_benchmark_worker(self):
        options = {'filter': {'q': .0025, 'r_down': .75}}
        env = runtime._model_worker_env(
            {'runtime': {'algorithm': 'ma_dreamer', 'state': 'astraea'},
             'state_options': options}, {}, '/tmp/model.pt',
            {'bandwidth_mbps': 100}, '/tmp/run',
            [{'start': 0, 'duration': 200}], '/tmp/state.csv', 'python')
        self.assertEqual(json.loads(env['SAO_STATE_CONFIG']), options)
        self.assertEqual(env['SAO_STATE'], 'astraea')



class AggregatePlotTest(unittest.TestCase):
    def test_latest_view_uses_results_outside_main_plot_selection(self):
        key = 'ma_dreamer_20261114-153152'
        cfg = {
            'latest_model_plots': True,
            'latest_model_baselines': ['astraea'],
            'plot_approaches': ['astraea'],
            'approaches': [{'data_folder': key, 'kind': 'model'}],
        }
        model = {'approach': key}
        baseline = {'approach': 'astraea'}
        figures = Path('/tmp/figures')
        self.assertEqual(list(plot_views(cfg, [model, baseline], figures)), [
            (figures, [baseline]),
            (figures / 'latest', [model, baseline]),
        ])

    def test_per_model_views_include_future_models_outside_main_plot_cohort(self):
        cfg = {
            'per_model_plots': True,
            'plot_approaches': ['old', 'astraea', 'cubic'],
            'approaches': [
                {'data_folder': 'old', 'kind': 'model'},
                {'data_folder': 'future', 'kind': 'model'},
                {'data_folder': 'waiting', 'kind': 'model'},
                {'data_folder': 'astraea', 'kind': 'astraea'},
                {'data_folder': 'cubic', 'kind': 'kernel'},
            ],
        }
        rows = [{'approach': key} for key in ('old', 'future', 'astraea', 'cubic')]
        figures = Path('/tmp/figures')
        views = list(plot_views(cfg, rows, figures))
        self.assertEqual(views, [
            (figures, [rows[0], rows[2], rows[3]]),
            (figures.parent / 'old', [rows[0], rows[2]]),
            (figures.parent / 'future', [rows[1], rows[2]]),
        ])
        # Missing Astraea must not suppress aggregates or masquerade as a comparison.
        missing = list(plot_views(cfg, rows[:2], figures))
        self.assertEqual(missing, [
            (figures, rows[:1]),
            (figures.parent / 'old', [rows[0]]),
            (figures.parent / 'future', [rows[1]]),
        ])
        self.assertEqual(missing[-1][1].missing_baselines, ['astraea'])
        self.assertIn('Model only', missing[-1][1].note)

    def test_saved_model_plot_reports_missing_and_then_restored_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = {'per_model_plots': True, 'plot_approaches': ['astraea'],
                   'approaches': [{'data_folder': 'model', 'kind': 'model'}]}
            model = {'approach': 'model'}
            for rows, missing in (([model], ['astraea']),
                                  ([model, {'approach': 'astraea'}], [])):
                target, view = next((path, view) for path, view in
                                    plot_views(cfg, rows, root / 'figures')
                                    if path == root / 'model')
                with plt.rc_context({'text.usetex': False}):
                    fig, ax = plt.subplots()
                    ax.plot([1, 2], [0.7, 0.8])
                    save_plot_view(fig, target / 'aggregate', view)
                status = json.loads((target / 'aggregate_plot_status.json').read_text())
                self.assertEqual(status['aggregate.pdf']['missing_baselines'], missing)
                self.assertTrue((target / 'aggregate.pdf').read_bytes().startswith(b'%PDF-'))
                self.assertFalse(list(root.rglob('*.png')))

    def test_benchmark_propagates_aggregate_plot_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            path.write_text(yaml.safe_dump({
                'output_root': 'data', 'approaches': [
                    {'data_folder': 'cubic', 'kind': 'kernel', 'kernel_cc': 'cubic'}],
                'benchmark': {'rtt_ms_values': [10], 'runs_per_cell': 1},
            }))
            with mock.patch.object(common, '_configure_tcp_buffers', return_value={}), \
                    mock.patch.object(common, '_ensure_kernel_cc_available'), \
                    mock.patch.object(common, '_approach_rows', return_value=[]), \
                    mock.patch.object(runtime, 'final_cleanup'):
                self.assertEqual(common.run(str(path), 'inter_rtt', lambda _: 1, []), 1)

    def test_comparison_requires_all_members_including_astraea(self):
        cfg = {'comparison_views': {'experience_mix': ['new', 'default', 'astraea']}}
        rows = [{'approach': key} for key in ('new', 'default', 'astraea', 'other')]
        figures = Path('/tmp/figures')
        self.assertEqual(list(plot_views(cfg, rows, figures)), [
            (figures, rows), (figures / 'experience_mix', rows[:3])])
        # Do not silently turn the requested three-way comparison into a
        # two-model plot if its required baseline is missing.
        self.assertEqual(list(plot_views(cfg, rows[:2], figures)), [
            (figures, rows[:2])])

    def test_latest_view_selects_timestamp_and_never_falls_back_to_old_data(self):
        cfg = {'latest_model_plots': True, 'approaches': [
            {'data_folder': 'model_20260930-172412', 'kind': 'model'},
            {'data_folder': 'model_20260806-214456', 'kind': 'model'},
            {'data_folder': 'kernel_20261001-000000', 'kind': 'kernel'},
        ], 'latest_model_baselines': ['astraea']}
        old = {'approach': 'model_20260806-214456'}
        new = {'approach': 'model_20260930-172412'}
        baseline = {'approach': 'astraea'}
        figures = Path('/tmp/figures')
        self.assertEqual(latest_model_key(cfg), new['approach'])
        self.assertEqual(list(plot_views(cfg, [old, new], figures)), [
            (figures, [old, new]), (figures / 'latest', [new])])
        self.assertEqual(list(plot_views(cfg, [old], figures)), [(figures, [old])])
        self.assertEqual(list(plot_views(cfg, [old, new, baseline], figures)), [
            (figures, [old, new, baseline]),
            (figures / 'latest', [new, baseline])])
        self.assertEqual(list(plot_views(cfg, [old, baseline], figures)), [
            (figures, [old, baseline])])

    def test_latest_keeps_final_when_earlier_episode_snapshots_are_registered(self):
        old = 'ma_dreamer_20261109-050318'
        final = 'ma_dreamer_20261110-075307'
        cases = [
            ([old, final + '_ep3000', final], final),
            ([old, final + '_ep3000'], final + '_ep3000'),
            ([final + '_ep500', final + '_ep3000'], final + '_ep3000'),
        ]
        for keys, expected in cases:
            for ordered in (keys, list(reversed(keys))):
                with self.subTest(keys=ordered):
                    cfg = {'approaches': [
                        {'kind': 'model', 'data_folder': key} for key in ordered
                    ]}
                    self.assertEqual(latest_model_key(cfg), expected)

    def test_responsiveness_one_bdp_outputs_are_written(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {
                'latest_model_plots': True,
                'per_model_plots': True,
                'approaches': [{
                    'data_folder': 'ma_dreamer_20260930-172412',
                    'plot_label': 'MA-Dreamer',
                }],
                'output_root': 'data',
                'benchmark': {'bdp_multipliers': [1]},
            }
            config_path = root / 'config.yaml'
            with config_path.open('w') as handle:
                yaml.safe_dump(config, handle)
            fields = [
                'approach', 'plot_label', 'error', 'mean_thr_mbps',
                'mean_scheduled_bw_mbps', 'mean_rtt_ms', 'p95_rtt_ms',
                'mean_scheduled_rtt_ms', 'mean_loss_ratio',
            ]
            for queue, tag in ((1, '1'),):
                qdir = root / 'data' / f'qmult{tag}'
                qdir.mkdir(parents=True)
                with (qdir / 'metrics.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    for offset in (0, 2):
                        writer.writerow({
                            'approach': 'ma_dreamer_20260930-172412', 'plot_label': 'Agent',
                            'error': '', 'mean_thr_mbps': 80 + queue + offset,
                            'mean_scheduled_bw_mbps': 100,
                            'mean_rtt_ms': 60 + offset,
                            'p95_rtt_ms': 90 + offset,
                            'mean_scheduled_rtt_ms': 50,
                            'mean_loss_ratio': 0.01 + offset / 1000,
                        })
            # plot_all runs this after the paper plotters, inheriting LaTeX.
            for use_tex in ((False, True) if shutil.which('latex') else (False,)):
                with self.subTest(use_tex=use_tex), plt.rc_context({'text.usetex': use_tex}):
                    self.assertEqual(
                        aggregate_plots.plot_responsiveness_aggregates(str(config_path)),
                        0,
                    )
            data = root / 'data'
            self.assertTrue((data / 'responsiveness_queue_summary.csv').is_file())
            with (data / 'responsiveness_queue_summary.csv').open(newline='') as handle:
                summary = list(csv.DictReader(handle))
            self.assertEqual(len(summary), 1)
            for row in summary:
                self.assertEqual(row['plot_label'], config['approaches'][0]['plot_label'])
                self.assertGreater(float(row['throughput_utilization_std']), 0.0)
                self.assertGreater(float(row['mean_rtt_inflation_std']), 0.0)
                self.assertGreater(float(row['p95_rtt_inflation_std']), 0.0)
            self.assertFalse(any(data.rglob('*heatmap*')))
            # The per-queue error-bar summary was retired; only CDFs are drawn.
            self.assertFalse(any(data.rglob('responsiveness_by_queue*')))
            model_dir = data / 'ma_dreamer_20260930-172412'
            self.assertTrue((model_dir / 'responsiveness_cdf_qmult1.pdf').is_file())
            status = json.loads((model_dir / 'aggregate_plot_status.json').read_text())
            self.assertEqual(status['responsiveness_cdf_qmult1.pdf']['missing_baselines'],
                             ['astraea', 'bbr3', 'cubic'])

    def test_responsiveness_cdf_adds_baselines_outside_model_selection(self):
        model = 'ma_dreamer_20261114-153152'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            queue = root / 'qmult1'
            queue.mkdir()
            fields = ['approach', 'error', 'mean_rtt_ms', 'p95_rtt_ms']
            for failed in (None, 'bbr3'):
                with self.subTest(failed=failed):
                    with (queue / 'metrics.csv').open('w', newline='') as handle:
                        writer = csv.DictWriter(handle, fieldnames=fields)
                        writer.writeheader()
                        for key in (model, 'cubic', 'astraea', 'bbr3'):
                            writer.writerow(dict(approach=key,
                                                 error='failed' if key == failed else '',
                                                 mean_rtt_ms=50, p95_rtt_ms=60))
                    with mock.patch.object(responsiveness.base, '_plot_summary_page') as page:
                        self.assertTrue(aggregate_plots._responsiveness_view_cdfs(
                            {}, root, root / model, [{'approach': model}], [1]))
                    expected = {model, 'cubic', 'astraea', 'bbr3'} - {failed}
                    self.assertEqual({row['approach'] for row in page.call_args.args[1]},
                                     expected)
                    status = json.loads((root / model / 'aggregate_plot_status.json').read_text())
                    entry = status['responsiveness_cdf_qmult1.pdf']
                    self.assertEqual(set(entry['approaches']), expected)
                    self.assertEqual(entry['missing_baselines'], [failed] if failed else [])


if __name__ == '__main__':
    unittest.main()
