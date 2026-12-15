"""Periodic, isolated checkpoint evaluation for supported MA-Dreamer learners.

The orchestrator drains collection at each boundary. The learner acknowledges
a file request between updates, saves its current weights, and waits without
discarding replay or optimizer state. Evaluation never connects to its replay.
"""

import argparse
from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

import yaml


class EpisodeGate:
    def __init__(self, every):
        self.every = int(every)
        self.boundary = self.every

    def blocked(self, dispatched):
        return self.every > 0 and dispatched >= self.boundary

    def due(self, completed, in_flight):
        return self.every > 0 and completed == self.boundary and in_flight == 0

    def advance(self):
        self.boundary += self.every


class StepGate:
    """Benchmark the learner's own step snapshots every ``every`` updates.

    Same interface as EpisodeGate. Dispatch stops once the snapshot for the
    next boundary exists on disk; the benchmark runs when collection has
    drained. The snapshot is the exact checkpoint benchmarked, so steps the
    learner takes while collection drains do not change the result.
    """

    def __init__(self, every, snapshot_path):
        self.every = int(every)
        self.boundary = self.every
        self._snapshot_path = snapshot_path
        self._ready = False

    def _poll(self):
        if self.every > 0 and not self._ready:
            self._ready = os.path.exists(self._snapshot_path(self.boundary))
        return self._ready

    def blocked(self, dispatched):
        return self._poll()

    def due(self, completed, in_flight):
        return self._poll() and in_flight == 0

    def checkpoint(self):
        return self._snapshot_path(self.boundary)

    def advance(self):
        self._ready = False
        self.boundary += self.every


def _pause_paths(checkpoint):
    return Path(str(checkpoint) + '.mini_pause'), Path(str(checkpoint) + '.mini_ready')


def _read_token(path):
    try:
        return path.read_text()
    except FileNotFoundError:
        return None


def _atomic_text(path, text):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def learner_pause_point(checkpoint, save):
    """Called only from the learner's main loop, outside an optimizer update."""
    request, ready = _pause_paths(checkpoint)
    token = _read_token(request)
    if token is None:
        return
    save()
    _atomic_text(ready, token)
    try:
        while _read_token(request) == token:
            time.sleep(0.1)
    finally:
        ready.unlink(missing_ok=True)


@contextmanager
def paused_learner(checkpoint, process, timeout=180):
    request, ready = _pause_paths(checkpoint)
    token = uuid.uuid4().hex
    _atomic_text(request, token)
    deadline = time.monotonic() + timeout
    try:
        while _read_token(ready) != token:
            if process is None or process.poll() is not None:
                raise RuntimeError('learner exited before mini benchmark snapshot')
            if time.monotonic() >= deadline:
                raise TimeoutError('learner did not acknowledge mini benchmark pause')
            time.sleep(0.1)
        yield
    finally:
        request.unlink(missing_ok=True)


def run_checkpoint(python, config, checkpoint, episode, timeout=1800, unit='episode'):
    """Use a separate process so benchmark workers never inherit training state.

    ``unit`` is 'episode' or 'step': what ``episode`` counts, and so how the
    results are labelled (``<run>_ep<N>`` or ``<run>_step<N>``).
    """
    if unit not in ('episode', 'step'):
        raise ValueError(f'unknown mini benchmark unit {unit!r}')
    command = [python, '-m', 'olympus.mini_benchmark', '--config', config,
               '--checkpoint', checkpoint, f'--{unit}', str(episode)]
    proc = subprocess.Popen(command, start_new_session=True)
    try:
        code = proc.wait(timeout=timeout)
        if code:
            raise RuntimeError(f'mini benchmark failed at {unit} {episode} (exit {code})')
    finally:
        # Includes interruption/timeouts and any grandchildren left by a failed
        # suite. The learner and idle collection slots belong to other groups.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def suite_configs(training, config_path, checkpoint, episode, unit='episode'):
    """Five RTTs x three repeats, plus 20 dynamic 200-second traces."""
    run_dir = Path(training['outputs']['run_dir']).resolve()
    options = training.get('mini_benchmark') or {}
    runtime = training['runtime']
    # Episode checkpoints keep their historical 'ep<N>' tag; step snapshots
    # are tagged 'step<N>' so the two series never mix.
    tag = f'step{episode}' if unit == 'step' else f'ep{episode}'
    label = f'{run_dir.name}_{tag}'
    plot_label = options.get('plot_label') or (
        f"{runtime['reward']} / {runtime['state']}")
    inference_label = ('deterministic' if options.get('deterministic_inference', False)
                       else 'stochastic')
    # mini_benchmark.plots: false drops the aggregate figures;
    # mini_benchmark.plot_episodes: false drops the per-run PDFs.
    plots = bool(options.get('plots', True))
    episode_plots = bool(options.get('plot_episodes', True))
    model = {
        'name': label, 'data_folder': label, 'kind': 'model',
        'algorithm': runtime['algorithm'],
        'implementation': runtime.get('implementation', runtime['algorithm']),
        'state': runtime['state'], 'reward': runtime['reward'],
        'environment': training['environment']['environment_setup'],
        'config': str(Path(config_path).resolve()),
        'checkpoint': str(Path(checkpoint).resolve()),
        'plot_label': f'{plot_label} / {unit} {episode} ({inference_label})',
    }
    # Use the project's actual deployed baseline definitions (BBRv3 registers
    # as "bbr" on this host; Astraea needs its released model and listener).
    registry = Path(__file__).resolve().parents[1] / 'olympus/configs/benchmarks/config.yaml'
    with registry.open() as handle:
        available = yaml.safe_load(handle)['approaches']
    baselines = []
    for name in ('cubic', 'astraea', 'bbr3'):
        baseline = next(a for a in available
                        if (a.get('data_folder') or a.get('name')) == name)
        baselines.append(dict(copy.deepcopy(baseline), enabled=True))
    bench = {
        'bandwidth_mbps': 100, 'runs_per_cell': 3, 'duration_s': 60,
        'first_flow_start_s': 0, 'second_flow_start_s': 15,
        'score_window_s': 30, 'measure_interval_s': 1.0,
        'n_parallel': 20, 'kernel_cport_base': 55000,
        'deterministic_inference': False,
        'tcp_buffer_multiplier': 22, 'disable_offload': True,
        'plots': plots, 'plot_episodes': episode_plots,
    }
    for suite in ('inter_rtt', 'intra_rtt', 'responsiveness'):
        # Fresh protocol directory prevents reuse of the older one-repeat
        # mini sweep or of responsiveness data with a different duration.
        suite_dir = run_dir / 'mini_benchmarks' / 'rtt5x3_resp20x200' / suite
        cfg = {
            'output_root': str(suite_dir / 'data'),
            'approaches': [model] + baselines,
            'plot_approaches': [label, 'cubic', 'astraea', 'bbr3'],
            'per_model_plots': plots,
            'per_model_baselines': ['cubic', 'astraea', 'bbr3'],
            'figure_subdir': tag,
            'benchmark': dict(bench, rtt_ms_values=[10, 50, 100, 150, 200]),
        }
        cfg['benchmark']['deterministic_inference'] = bool(
            options.get('deterministic_inference', False))
        cfg['benchmark'][suite] = (
            {'fixed_flow_rtt_ms': 10, 'bdp_multipliers': [1]}
            if suite == 'inter_rtt' else
            {'bdp_multipliers': [1]})
        if suite == 'responsiveness':
            cfg['preserve_training_learner'] = True
            cfg['aggregate_plot_mode'] = 'cdf'
            cfg['benchmark'] = {
                'name': 'mini_random_bw_discrete_rtt_15s_200s',
                'runs': 20, 'n_parallel': 20, 'duration_s': 200,
                'change_interval_s': 15, 'bw_min_mbps': 10, 'bw_max_mbps': 100,
                'rtt_ms_values': list(range(10, 201, 10)),
                'bdp_multipliers': [1], 'seed_offset': 0, 'flows': 1,
                'measure_interval_s': 1.0, 'kernel_cport_base': 33000,
                'plot_episodes': episode_plots, 'plots': plots,
                'deterministic_inference': bool(options.get('deterministic_inference', False)),
            }
        yield suite, suite_dir / f'config_{tag}.yaml', cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument('--episode', type=int)
    which.add_argument('--step', type=int)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    unit = 'step' if args.step is not None else 'episode'
    count = args.step if args.step is not None else args.episode
    tag = f'step{count}' if unit == 'step' else f'ep{count}'
    with open(args.config) as handle:
        training = yaml.safe_load(handle)
    from benchmarks.common import run
    from olympus.mini_benchmark_plots import plot_fairness
    from benchmarks.responsiveness.benchmark import main as responsiveness
    for suite, path, cfg in suite_configs(
            training, args.config, args.checkpoint, count, unit):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w') as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False)
        cli = ['--config', str(path)] + (['--dry-run'] if args.dry_run else [])
        if suite == 'responsiveness':
            result = responsiveness(cli)
        else:
            result = run(str(path), suite, plot_fairness, cli)
        if result:
            return result
    if not args.dry_run:
        result_dir = (Path(training['outputs']['run_dir']) / 'mini_benchmarks'
                      / 'rtt5x3_resp20x200')
        (result_dir / f'completed_{tag}.json').write_text(json.dumps({
            unit: count, 'checkpoint': str(Path(args.checkpoint).resolve()),
            'deterministic_inference': bool((training.get('mini_benchmark') or {})
                                            .get('deterministic_inference', False)),
        }, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
