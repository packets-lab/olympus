"""Run discovery, checkpoint selection and held-out episode lists.

Nothing here imports torch: the parent process only decides *what* to score.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

OLYMPUS = Path(__file__).resolve().parents[1]
REPO = OLYMPUS.parent
MODELS_DIR = OLYMPUS / 'models'
DEFAULT_OUT = OLYMPUS / 'data' / 'world_model_eval'

SUPPORTED = ('ma_dreamer',)

_CKPT_RE = re.compile(r'_(\d+)_cwnd_model\.pt$')
_AGENT_RE = re.compile(r'_ep(\d+)_a(\d+)\.csv$')
_TEAM_RE = re.compile(r'_ep(\d+)_reward_components\.csv$')

# An episode CSV modified this recently may still be being written.
_WRITING_S = 60.0
# Episode start must clear the checkpoint write by this much.
_START_SLACK_S = 1.0


@dataclass
class Checkpoint:
    path: str
    episode: Optional[int]   # None for the rolling checkpoint and snapshots
    mtime: float
    snapshot: bool = False

    @property
    def tag(self) -> str:
        if self.snapshot:
            return 'snap-' + time.strftime('%Y%m%d-%H%M%S', time.localtime(self.mtime))
        return 'rolling' if self.episode is None else f'ep{self.episode:06d}'


@dataclass
class Run:
    name: str
    path: Path
    cfg: dict
    config_path: Path
    implementation: str
    state: str
    action: str
    reward: str
    n_parallel: int
    probe: dict
    skip: str = ''

    @property
    def family(self) -> str:
        return 'flat'


def implementation_of(cfg: dict) -> str:
    """Same rule as ``orchestrator._algorithm_implementation``."""
    runtime = cfg.get('runtime') or {}
    return str(runtime.get('implementation', runtime.get('algorithm', ''))).strip()


def probe_settings(cfg: dict) -> dict:
    """BBR probe settings the workers ran with (``orchestrator._bbr_probe_env``)."""
    top = cfg.get('bbr_probe') or {}
    per_alg = (cfg.get('agent') or {}).get('bbr_probe') or {}

    def get(key, default):
        if key in top:
            return top[key]
        return per_alg.get(key, default)

    if not bool(get('enabled', False)):
        return {}
    return {'interval_s': float(get('interval_s', 5.0)),
            'duration_s': float(get('duration_s', 0.2))}


def max_agents_of(cfg: dict) -> int:
    """Agent slots the learner allocated (``agent.max_agents`` or the largest
    ``sweep.flows`` count), as ``_max_flow_count`` in the learners."""
    configured = (cfg.get('agent') or {}).get('max_agents')
    if configured is not None:
        return max(1, int(configured))
    spec = (cfg.get('sweep') or {}).get('flows', 2)
    if isinstance(spec, str):
        text = spec.strip()
        if '-' in text:
            lo, hi = text.split('-', 1)
            spec = range(int(lo), int(hi) + 1)
        else:
            spec = [int(text)]
    elif not isinstance(spec, (list, tuple)):
        spec = [spec]
    return max(max(1, int(v)) for v in (spec or [2]))


def state_columns(index: Dict[int, dict]) -> int:
    """Number of ``s<i>`` observation columns in the episode logs."""
    first = next(iter(index[min(index)]['agents'].values()))
    return sum(1 for c in _csv_header(first) if re.fullmatch(r's\d+', c))


def resolve_run(token: str) -> Path:
    """Accept a run directory, a run name under ``olympus/models``, or a suffix."""
    path = Path(token)
    if path.is_dir():
        return path.resolve()
    if (MODELS_DIR / token).is_dir():
        return (MODELS_DIR / token).resolve()
    matches = sorted(p for p in MODELS_DIR.iterdir()
                     if p.is_dir() and p.name.endswith(token))
    if len(matches) == 1:
        return matches[0].resolve()
    if not matches:
        raise SystemExit(f'no run matches {token!r} in {MODELS_DIR}')
    raise SystemExit(f'{token!r} is ambiguous: {", ".join(p.name for p in matches)}')


def discover() -> List[Path]:
    if not MODELS_DIR.is_dir():
        return []
    return sorted(p for p in MODELS_DIR.iterdir()
                  if (p / 'telemetry' / 'config.resolved.yaml').is_file())


def _csv_header(path: str) -> List[str]:
    with open(path) as handle:
        return handle.readline().strip().split(',')


def load_run(path: Path, index: Optional[dict] = None) -> Run:
    config_path = path / 'telemetry' / 'config.resolved.yaml'
    cfg = {}
    if config_path.is_file():
        with open(config_path) as handle:
            cfg = yaml.safe_load(handle) or {}
    runtime = cfg.get('runtime') or {}
    run = Run(
        name=path.name, path=path, cfg=cfg, config_path=config_path,
        implementation=implementation_of(cfg),
        state=str(runtime.get('state', '')), action=str(runtime.get('action', '')),
        reward=str(runtime.get('reward', '')),
        n_parallel=max(1, int(cfg.get('n_parallel', 1) or 1)),
        probe=probe_settings(cfg))
    if not cfg:
        run.skip = 'no telemetry/config.resolved.yaml'
    elif run.implementation not in SUPPORTED:
        run.skip = f'implementation {run.implementation!r} has no supported world model'
    elif not checkpoints(run):
        run.skip = 'no checkpoints'
    else:
        index = episode_index(path) if index is None else index
        if not index:
            run.skip = 'no episode logs'
        else:
            first = next(iter(index[min(index)]['agents'].values()))
            if 'group_step' not in _csv_header(first):
                run.skip = 'episode logs have no group_step, so flows cannot be aligned'
    return run


def snapshot_dir(run: Run, out_dir: Path) -> Path:
    return Path(out_dir) / run.name / 'snapshots'


def checkpoints(run: Run, out_dir: Optional[Path] = None) -> List[Checkpoint]:
    """Numbered snapshots, ``--snapshot`` copies and the rolling checkpoint.

    Numbered snapshots come first in episode order, then the rest by write
    time. Every copy is ``shutil.copy2``, so it keeps the learner's write
    time. A rolling checkpoint identical to a copy is dropped.
    """
    found = []
    folders = [(run.path / 'checkpoints', False)]
    if out_dir is not None:
        folders.append((snapshot_dir(run, out_dir), True))
    for folder, snapshot in folders:
        if not folder.is_dir():
            continue
        for entry in os.scandir(folder):
            if not entry.name.endswith('.pt'):
                continue
            match = None if snapshot else _CKPT_RE.search(entry.name)
            if not snapshot and not entry.name.endswith('_cwnd_model.pt'):
                continue
            stat = entry.stat()
            found.append((Checkpoint(entry.path, int(match.group(1)) if match else None,
                                     stat.st_mtime, snapshot), stat.st_size))
    copies = {(c.mtime, size) for c, size in found if c.episode is not None or c.snapshot}
    out = [c for c, size in found
           if c.episode is not None or c.snapshot or (c.mtime, size) not in copies]
    return sorted(out, key=lambda c: (c.episode is None, c.episode or 0, c.mtime))


def is_training(index: Dict[int, dict], within_s: float = 900.0) -> bool:
    """True while the run is still writing episodes."""
    if not index:
        return False
    try:
        last = max(os.path.getmtime(p) for p in index[max(index)]['agents'].values())
    except OSError:
        return False
    return time.time() - last < within_s


def take_snapshot(run: Run, out_dir: Path, index: Dict[int, dict]) -> Optional[Checkpoint]:
    """``copy2`` the rolling checkpoint of a run that is still training into
    ``out_dir`` (keeping its write time), so the episodes that begin after it
    can later score it held out. A finished run never gets such episodes."""
    import shutil

    rolling = [c for c in checkpoints(run) if c.episode is None]
    if not rolling or not is_training(index):
        return None
    source = rolling[0]
    folder = snapshot_dir(run, out_dir)
    snap = Checkpoint('', None, source.mtime, True)
    target = folder / f'{snap.tag}.pt'
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.tmp')
        shutil.copy2(source.path, tmp)
        if os.path.getmtime(tmp) != os.path.getmtime(source.path):
            tmp.unlink()        # rewritten while copying; try again later
            return None
        os.replace(tmp, target)
    snap.path = str(target)
    return snap


def episode_index(run_dir: Path) -> Dict[int, dict]:
    """``{episode: {'agents': {agent_id: csv}, 'team': csv or None}}``."""
    folder = Path(run_dir) / 'episodes'
    index: Dict[int, dict] = {}
    if not folder.is_dir():
        return index
    for entry in os.scandir(folder):
        name = entry.name
        match = _AGENT_RE.search(name)
        if match:
            ep = index.setdefault(int(match.group(1)), {'agents': {}, 'team': None})
            ep['agents'][int(match.group(2))] = entry.path
            continue
        match = _TEAM_RE.search(name)
        if match:
            index.setdefault(int(match.group(1)), {'agents': {}, 'team': None})[
                'team'] = entry.path
    return {ep: v for ep, v in sorted(index.items()) if v['agents']}


def _last_t_s(path: str) -> float:
    """Episode seconds of the last row (first CSV column), read from the tail."""
    with open(path, 'rb') as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - 4096))
        lines = handle.read().splitlines()
    for line in reversed(lines):
        try:
            return float(line.split(b',', 1)[0])
        except ValueError:
            continue
    return 0.0


def held_out(run: Run, ckpt: Checkpoint, index: Dict[int, dict], limit: int,
             now: Optional[float] = None) -> List[int]:
    """The first ``limit`` episodes that began after ``ckpt`` was written.

    An episode is held out only if its start (last write minus its own
    duration) is after the checkpoint's write time, so the checkpoint cannot
    have trained on any of it. For a numbered snapshot the episode must also
    be dispatched after the snapshot's episode count was reached
    (``N + n_parallel``), which still holds where log time is simulated time.
    """
    now = time.time() if now is None else now
    first = 0 if ckpt.episode is None else ckpt.episode + run.n_parallel
    out = []
    for ep, entry in index.items():
        if ep < first:
            continue
        paths = list(entry['agents'].values())
        try:
            last_write = max(os.path.getmtime(p) for p in paths)
        except OSError:
            continue
        if last_write <= ckpt.mtime or now - last_write < _WRITING_S:
            continue
        began = last_write - max(_last_t_s(p) for p in paths)
        if began <= ckpt.mtime + _START_SLACK_S:
            continue
        out.append(ep)
        if len(out) >= limit:
            break
    return out


def latest_episodes(index: Dict[int, dict], limit: int,
                    now: Optional[float] = None) -> List[int]:
    """The newest finished episodes, for scoring other runs' models on them."""
    now = time.time() if now is None else now
    out = []
    for ep in sorted(index, reverse=True):
        try:
            last_write = max(os.path.getmtime(p) for p in index[ep]['agents'].values())
        except OSError:
            continue
        if now - last_write >= _WRITING_S:
            out.append(ep)
        if len(out) >= limit:
            break
    return sorted(out)


def select(run: Run, index: Dict[int, dict], mode: str, episodes: int,
           min_episodes: int, out_dir: Optional[Path] = None
           ) -> List[Tuple[Checkpoint, List[int]]]:
    """Checkpoints to score, each with its held-out episodes.

    ``latest``: the newest checkpoint with ``episodes`` held-out episodes,
    else the newest with at least ``min_episodes``. ``all``: every checkpoint
    with at least ``min_episodes``. Otherwise a comma list of snapshot episode
    numbers, ``rolling`` and/or ``snap-...`` tags.
    """
    ckpts = checkpoints(run, out_dir)
    if mode == 'latest':
        fallback = None
        for ckpt in reversed(ckpts):
            eps = held_out(run, ckpt, index, episodes)
            if len(eps) >= episodes:
                return [(ckpt, eps)]
            if fallback is None and len(eps) >= min_episodes:
                fallback = (ckpt, eps)
        return [fallback] if fallback else []
    if mode == 'all':
        chosen = ckpts
    else:
        wanted = {w.strip() for w in mode.split(',') if w.strip()}
        chosen = [c for c in ckpts
                  if c.tag in wanted
                  or (c.episode is not None and str(c.episode) in wanted)]
    out = []
    for ckpt in chosen:
        eps = held_out(run, ckpt, index, episodes)
        if len(eps) >= min_episodes:
            out.append((ckpt, eps))
    return out


def child_env(run: Run, threads: int) -> dict:
    """Environment that makes the model module load this run's plugins."""
    from olympus.common.action_plugins import action_env

    env = dict(os.environ)
    env.update(action_env(run.cfg))
    env['SAO_STATE'] = run.state
    env['SAO_CONFIG'] = str(run.config_path)
    env['PYTHONPATH'] = os.pathsep.join(
        [str(REPO)] + [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p])
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[key] = str(threads)
    return env
