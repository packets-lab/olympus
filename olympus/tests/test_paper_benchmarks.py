import threading
import tempfile
import time
import unittest
from pathlib import Path

from benchmarks import common as benchmark
from benchmarks.intra import plot
from olympus.environments.base import NetworkEnv


class PaperBenchmarkConfigTests(unittest.TestCase):
    def setUp(self):
        self.bench = benchmark._bench_cfg({})

    def test_default_matrix_matches_paper(self):
        cases = benchmark._cases(self.bench, 'inter_rtt') + benchmark._cases(self.bench, 'intra_rtt')
        self.assertEqual(len(cases), 2 * 10 * 5)
        self.assertEqual(self.bench['duration_s'], 200)
        self.assertEqual(self.bench['second_flow_start_s'], 50)
        self.assertEqual(self.bench['score_window_s'], 100)

    def test_inter_rtt_queue_uses_joining_flow_bdp(self):
        qsize = benchmark._queue_bytes(100, 200, 1)
        self.assertEqual(qsize, int(100 * (2 ** 20) * 0.2 / 8))
        self.assertEqual(
            benchmark._flow_rtts('inter_rtt', 200, self.bench, 2), [20.0, 200.0])

    def test_intra_trials_have_distinct_reproducible_seeds(self):
        cases = benchmark._cases(self.bench, 'intra_rtt')
        self.assertEqual(cases, benchmark._cases(self.bench, 'intra_rtt'))
        self.assertEqual(len({c['seed'] for c in cases}), len(cases))
        self.assertEqual(benchmark._flow_rtts('intra_rtt', 40, self.bench, 2),
                         [40.0, 40.0])


class _ScheduleProbe(NetworkEnv):
    def __init__(self):
        self.events = []

    def start(self):
        pass

    def setup_environment(self, link_schedule=None):
        super().setup_environment(link_schedule)

    def start_episode(self, monitor_interval=0.1, start_delays=None,
                      flow_durations=None, episode_start=None):
        pass

    def wait(self):
        pass

    def stop(self):
        pass

    def change_link(self, bw=None, delay=None, loss=None):
        self.events.append(('change', bw, delay, loss))

    def interrupt_link(self, outage_ms=0.0):
        self.events.append(('outage', outage_ms))


class LinkOutageScheduleTests(unittest.TestCase):
    def test_outage_entries_use_interrupt_primitive(self):
        env = _ScheduleProbe()
        env._replay_link_schedule(
            [{'t': 0, 'outage_ms': 75}, {'t': 0, 'bw': 50}],
            time.monotonic(), threading.Event())
        self.assertEqual(env.events[0], ('outage', 75.0))
        self.assertEqual(env.events[1], ('change', 50, None, None))


class PaperPlotTests(unittest.TestCase):
    def test_paper_style_plot_writes_pdf_only(self):
        rows = [{
            'suite': 'intra_rtt', 'approach': 'agent',
            'bdp_multiplier': '1', 'rtt_ms': str(rtt),
            'goodput_ratio_total_mean': '0.9',
            'goodput_ratio_total_std': '0.02',
        } for rtt in (20, 40)]
        with tempfile.TemporaryDirectory() as directory, plot.plt.rc_context():
            stem = Path(directory) / 'figure'
            plot.style.use_science()
            plot.plt.rcParams['text.usetex'] = False
            self.assertTrue(plot._figure(
                rows, ['agent'], {}, 1.0, 'goodput_ratio_total_mean',
                'goodput_ratio_total_std', 'Goodput ratio', stem))
            self.assertEqual(list(Path(directory).iterdir()), [stem.with_suffix('.pdf')])
            self.assertTrue(stem.with_suffix('.pdf').read_bytes().startswith(b'%PDF-'))
