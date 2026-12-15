#!/usr/bin/env python3
"""Run a named profile or a selection of Olympus experiments."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.plot_views import latest_model_key

APPROACHES_CONFIG = ROOT / 'olympus' / 'configs' / 'benchmarks' / 'config.yaml'
LOG_DIR = HERE / 'logs'

# Suite name, runner and deterministic config. Runs use the
# config_stochastic.yaml beside each config unless --deterministic is given.
BENCHMARKS = (
    ('inter-rtt', HERE / 'inter' / 'benchmark.py', ROOT / 'olympus' / 'configs' / 'benchmarks' / 'inter' / 'config.yaml'),
    ('intra-rtt', HERE / 'intra' / 'benchmark.py', ROOT / 'olympus' / 'configs' / 'benchmarks' / 'intra' / 'config.yaml'),
    ('efficiency', HERE / 'efficiency' / 'benchmark.py', ROOT / 'olympus' / 'configs' / 'benchmarks' / 'efficiency' / 'config.yaml'),
    (
        'responsiveness',
        HERE / 'responsiveness' / 'benchmark.py',
        ROOT / 'olympus' / 'configs' / 'benchmarks' / 'responsiveness' / 'config.yaml',
    ),
    ('bandwidth', HERE / 'bandwidth' / 'benchmark.py', ROOT / 'olympus' / 'configs' / 'benchmarks' / 'bandwidth' / 'config.yaml'),
    (
        'responsiveness-loss',
        HERE / 'responsiveness' / 'benchmark.py',
        ROOT / 'olympus' / 'configs' / 'benchmarks' / 'responsiveness_loss' / 'config.yaml',
    ),
    ('three-flow', HERE / 'intra' / 'three_flow' / 'benchmark.py',
     ROOT / 'olympus' / 'configs' / 'benchmarks' / 'intra' / 'three_flow' / 'config.yaml'),
    ('four-flow', HERE / 'intra' / 'four_flow' / 'benchmark.py',
     ROOT / 'olympus' / 'configs' / 'benchmarks' / 'intra' / 'four_flow' / 'config.yaml'),
    ('five-flow', HERE / 'intra' / 'five_flow' / 'benchmark.py',
     ROOT / 'olympus' / 'configs' / 'benchmarks' / 'intra' / 'five_flow' / 'config.yaml'),
    ('inter-five-flow', HERE / 'inter' / 'five_flow' / 'benchmark.py',
     ROOT / 'olympus' / 'configs' / 'benchmarks' / 'inter' / 'five_flow' / 'config.yaml'),
    ('inter-five-flow-inverse', HERE / 'inter' / 'five_flow_inverse' / 'benchmark.py',
     ROOT / 'olympus' / 'configs' / 'benchmarks' / 'inter' / 'five_flow_inverse' / 'config.yaml'),
)

TIME_SERIES = ('responsiveness', 'responsive_fairness', 'fairness',
               'inter_rtt_fairness', 'convergence_4flow')
PROFILES = {
    'sweep': BENCHMARKS,
    'reference': tuple((name, runner, path.with_name('config_reference.yaml'))
                       for name, runner, path in BENCHMARKS
                       if name in {'inter-rtt', 'intra-rtt', 'efficiency'}),
    'emulation': tuple((key.replace('_', '-'), HERE / 'emulation' / key / f'{key}.py',
                        ROOT / 'olympus' / 'configs' / 'benchmarks' / 'emulation' / key / 'config.yaml') for key in TIME_SERIES),
    'scenarios': tuple((key.replace('_', '-'), HERE / 'scenarios' / 'common.py',
                        ROOT / 'olympus' / 'configs' / 'benchmarks' / 'scenarios' / key / 'config.yaml') for key in TIME_SERIES),
}

PROGRESS_RE = re.compile(r'\((\d+)/(\d+)\)')
ERROR_RE = re.compile(r'traceback|error|exception|failed', re.IGNORECASE)


class C:
    """ANSI styles, disabled for redirected output or when NO_COLOR is set."""

    enabled = sys.stdout.isatty() and os.environ.get('NO_COLOR') is None
    RESET = '\033[0m' if enabled else ''
    BOLD = '\033[1m' if enabled else ''
    DIM = '\033[2m' if enabled else ''
    RED = '\033[31m' if enabled else ''
    GREEN = '\033[32m' if enabled else ''
    BLUE = '\033[34m' if enabled else ''
    CYAN = '\033[36m' if enabled else ''
    GREY = '\033[90m' if enabled else ''


def _fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f'{seconds}s'
    if seconds < 3600:
        return f'{seconds // 60}m{seconds % 60:02d}s'
    return f'{seconds // 3600}h{(seconds % 3600) // 60:02d}m'


def _term_width() -> int:
    try:
        return shutil.get_terminal_size((100, 24)).columns
    except OSError:
        return 100


def _print(message: str = '') -> None:
    print(message, flush=True)


class _Bar:
    """Single-line progress display for one benchmark suite."""

    def __init__(self, name: str, index: int, count: int):
        self.name = name
        self.index = index
        self.count = count
        self.completed = 0
        self.total = 0
        self.run = ''
        self.phase = 0
        self.started = time.monotonic()
        self.active = C.enabled

    def update_from_line(self, line: str) -> bool:
        matches = PROGRESS_RE.findall(line)
        if not matches:
            return False
        completed, total = (int(value) for value in matches[-1])
        # Each approach (and each responsiveness queue) resets its own counter.
        if total != self.total or completed < self.completed:
            if self.total:
                self.phase += 1
            self.total = total
        self.completed = completed
        run = re.search(r'run=(\d+)/(\d+)', line)
        self.run = f'{run.group(1)}/{run.group(2)}' if run else ''
        return True

    def render(self) -> None:
        if not self.active:
            return
        head = (
            f'{C.BOLD}{C.CYAN}[{self.index}/{self.count}] '
            f'{self.name}{C.RESET}')
        fraction = self.completed / self.total if self.total else 0.0
        fraction = max(0.0, min(1.0, fraction))
        percent = int(fraction * 100)
        elapsed = _fmt_time(time.monotonic() - self.started)
        counter = f'{self.completed}/{self.total}' if self.total else '...'
        extras = []
        if self.run:
            extras.append(f'run {self.run}')
        if self.phase:
            extras.append(f'phase {self.phase + 1}')
        extra = ('  ' + C.GREY + ' '.join(extras) + C.RESET) if extras else ''
        prefix = f'\r\033[K{head}  {counter:>9}  '
        suffix = (
            f'  {C.GREEN}{percent:3d}%{C.RESET}{extra}  '
            f'{C.GREY}{elapsed}{C.RESET}')
        plain_length = (
            len(self.name) + len(f'[{self.index}/{self.count}] ') + 11
            + len(f'{percent:3d}%') + len(elapsed)
            + sum(len(value) for value in extras) + 12)
        width = max(10, min(40, _term_width() - plain_length))
        filled = int(width * fraction)
        bar = (
            C.GREEN + '█' * filled + C.GREY + '░' * (width - filled)
            + C.RESET)
        sys.stdout.write(prefix + bar + suffix)
        sys.stdout.flush()

    def finish(self, ok: bool, elapsed: float, detail: str = '') -> None:
        symbol = f'{C.GREEN}✓{C.RESET}' if ok else f'{C.RED}✗{C.RESET}'
        label = (
            f'{C.GREEN}done{C.RESET}' if ok
            else f'{C.RED}{C.BOLD}FAILED{C.RESET}')
        tail = f'  {C.GREY}{detail}{C.RESET}' if detail else ''
        if self.active:
            sys.stdout.write('\r\033[K')
            sys.stdout.flush()
        _print(
            f'{symbol} {C.BOLD}[{self.index}/{self.count}] '
            f'{self.name}{C.RESET} {label} '
            f'{C.GREY}in {_fmt_time(elapsed)}{C.RESET}{tail}')


def _label(approach: dict) -> str:
    return str(approach.get('data_folder') or approach.get('name') or '').strip()


def _approaches(requested=None, profile='sweep') -> list:
    with APPROACHES_CONFIG.open() as handle:
        registry = yaml.safe_load(handle)
    configured = registry['approaches']
    if not requested:
        return registry['profiles'][profile]

    selected = []
    for value in requested:
        if value == 'latest_model':
            value = latest_model_key({'approaches': configured})
        matches = [
            item for item in configured
            if value in {_label(item), str(item.get('name') or '').strip()}
        ]
        if len(matches) != 1:
            available = ', '.join(_label(item) for item in configured)
            raise SystemExit(
                f'[benchmarks] unknown or ambiguous approach {value!r}; '
                f'available: {available}')
        label = _label(matches[0])
        if label not in selected:
            selected.append(label)
    return selected


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run Olympus benchmarks.')
    parser.add_argument('--list', action='store_true', help='list profiles, experiments and controllers')
    parser.add_argument('--profile', choices=PROFILES, default='sweep')
    parser.add_argument('--approach', action='append', help='controller from olympus/configs/benchmarks/config.yaml, repeatable')
    parser.add_argument('--experiment', action='append', help='experiment in this profile, repeatable')
    parser.add_argument('--debug', action='store_true', help='use the short scenario matrix')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--deterministic', action='store_true', help='sweep with mean actions')
    mode.add_argument('--stochastic', action='store_true', help='sweep with sampled actions (default)')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--keep-going', action='store_true')
    parser.add_argument(
        '-v', '--verbose', action='store_true',
        help='stream raw child output instead of the condensed progress bar')
    return parser.parse_args(argv)


def _run(spec: tuple, approaches: list, dry_run: bool, log_path: Path,
         bar: _Bar, verbose: bool) -> int:
    name, runner, config = spec
    if runner.parent.name == 'scenarios':
        command = [sys.executable, '-m', 'benchmarks.scenarios.common',
                   '--config', str(config.with_name('config.yaml'))]
        if config.name == 'debug.yaml':
            command.append('--debug')
    else:
        command = [sys.executable, str(runner), '--config', str(config)]
    for approach in approaches:
        command.extend(['--approach', approach])
    if dry_run:
        command.append('--dry-run')

    last_lines = []
    bar.render()
    with log_path.open('w') as log, subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as process:
        for line in process.stdout:
            log.write(line)
            stripped = line.rstrip('\n')
            last_lines.append(stripped)
            if len(last_lines) > 30:
                last_lines.pop(0)
            if verbose:
                print(line, end='', flush=True)
            elif bar.update_from_line(stripped):
                bar.render()
        returncode = process.wait()

    if returncode and not verbose:
        if bar.active:
            sys.stdout.write('\r\033[K')
        for line in last_lines[-8:]:
            color = C.RED if ERROR_RE.search(line) else C.GREY
            _print(f'  {color}{line}{C.RESET}')
    return returncode


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.list:
        for profile, specs in PROFILES.items():
            print(f'{profile:12} ' + ', '.join(spec[0] for spec in specs))
            print('    Defaults  ' + ', '.join(_approaches(profile=profile)))
        return 0
    profile = args.profile
    if args.debug and profile != 'scenarios':
        raise SystemExit('--debug requires --profile scenarios')
    if (args.deterministic or args.stochastic) and profile != 'sweep':
        raise SystemExit('Action sampling flags apply only to the sweep profile')
    specs = PROFILES[profile]
    wanted = set(args.experiment or [])
    unknown = wanted - {spec[0] for spec in specs}
    if unknown:
        raise SystemExit(f'Unknown {profile} experiments {sorted(unknown)}. See --list.')
    suites = [spec for spec in specs if not wanted or spec[0] in wanted]
    approaches = _approaches(args.approach, profile)
    if profile == 'scenarios':
        if not args.approach:
            approaches = []  # each scenario defines its own checkpoint matrix
        if args.debug:
            suites = [(name, runner, path.with_name('debug.yaml'))
                      for name, runner, path in suites]
    elif not args.dry_run and os.geteuid() != 0:
        raise SystemExit('Mininet requires root. Run with sudo -E and the training Python.')
    if profile == 'sweep' and not args.deterministic:
        suites = [(name, runner, path.with_name('config_stochastic.yaml'))
                  for name, runner, path in suites]
    for name, runner, path in suites:
        if not runner.is_file() or not path.is_file():
            raise SystemExit(f'Incomplete experiment {name} in {path.parent}')
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    failures = []
    total_started = time.monotonic()

    rule = C.GREY + '─' * min(_term_width(), 70) + C.RESET
    _print(rule)
    _print(
        f'{C.BOLD}{C.BLUE}Olympus {profile}{C.RESET}  '
        f'{len(suites)} experiment(s){" · dry-run" if args.dry_run else ""}')
    _print('  Controllers  ' + (', '.join(approaches) or 'from each scenario matrix'))
    _print(f'  {C.CYAN}benchmarks{C.RESET} {", ".join(s[0] for s in suites)}')
    _print(f'  {C.CYAN}logs{C.RESET}       {C.GREY}{LOG_DIR}{C.RESET}')
    _print(rule)
    for index, spec in enumerate(suites, start=1):
        log_path = LOG_DIR / f'{stamp}_{index:02d}_{spec[0]}.log'
        bar = _Bar(spec[0], index, len(suites))
        started = time.monotonic()
        returncode = _run(
            spec, approaches, args.dry_run, log_path, bar, args.verbose)
        elapsed = time.monotonic() - started
        if returncode:
            failures.append((spec[0], returncode))
            bar.finish(False, elapsed, f'exit {returncode} · log: {log_path.name}')
            if not args.keep_going:
                break
        else:
            bar.finish(True, elapsed)

    total_elapsed = time.monotonic() - total_started
    _print(rule)
    if failures:
        detail = ', '.join(f'{name} (exit {code})' for name, code in failures)
        _print(
            f'{C.RED}{C.BOLD}✗ failed{C.RESET} after '
            f'{C.BOLD}{_fmt_time(total_elapsed)}{C.RESET}: '
            f'{C.RED}{detail}{C.RESET}')
        return 1
    _print(
        f'{C.GREEN}{C.BOLD}✓ all {len(suites)} benchmark(s) completed{C.RESET} '
        f'in {C.BOLD}{_fmt_time(total_elapsed)}{C.RESET}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
