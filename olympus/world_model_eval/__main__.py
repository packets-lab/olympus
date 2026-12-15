"""Compare how well trained MA-Dreamer world models predict the network.

    venv_training/bin/python -m olympus.world_model_eval            # every run
    venv_training/bin/python -m olympus.world_model_eval 153152 215207
    venv_training/bin/python -m olympus.world_model_eval 011259 --checkpoints all
    venv_training/bin/python -m olympus.world_model_eval --data-run 153152   # common test set
    venv_training/bin/python -m olympus.world_model_eval --list

See ``olympus/world_model_eval/__init__.py`` for the measure. Results are
cached per checkpoint under ``--out`` and reused while the checkpoint and
settings are unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from olympus.world_model_eval import report
from olympus.world_model_eval import runs as R


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog='python -m olympus.world_model_eval',
        description='Held-out forecast skill of MA-Dreamer world models.')
    p.add_argument('runs', nargs='*',
                   help='run names, directories or unique suffixes '
                        '(default: every run under olympus/models)')
    p.add_argument('--checkpoints', default='latest',
                   help="'latest' (newest with enough held-out episodes), 'all', or a "
                        "comma list of snapshot episode numbers and/or 'rolling'")
    p.add_argument('--episodes', type=int, default=200,
                   help='held-out episodes to draw windows from (default 200)')
    p.add_argument('--min-episodes', type=int, default=20,
                   help='skip checkpoints with fewer held-out episodes (default 20)')
    p.add_argument('--windows', type=int, default=1000, help='forecast windows (default 1000)')
    p.add_argument('--horizon', type=int, default=30, help='forecast ticks (default 30)')
    p.add_argument('--context', type=int, default=48, help='filtered ticks (default 48)')
    p.add_argument('--min-context', type=int, default=16,
                   help='ticks of unchanged flow set required before the origin (default 16)')
    p.add_argument('--samples', type=int, default=16, help='sampled rollouts (default 16)')
    p.add_argument('--trail', type=int, default=16, help='trailing-mean baseline ticks (default 16)')
    p.add_argument('--batch', type=int, default=250, help='windows per forward batch')
    p.add_argument('--bootstrap', type=int, default=1000, help='bootstrap resamples')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--by-flows', nargs='?', const=300, type=int, default=None, metavar='N',
                   help='also score N windows (default 300) for each number of flows '
                        'present, for a skill-by-flow-count comparison')
    p.add_argument('--no-action-check', action='store_true',
                   help='skip the shuffled-action rollout (action gain)')
    p.add_argument('--data-run',
                   help="score every model on this run's newest episodes (a common test "
                        'set; only runs with the same state and action are scored)')
    p.add_argument('--device', default='cpu', help="torch device (default cpu)")
    p.add_argument('--jobs', type=int, default=3, help='checkpoints scored in parallel')
    p.add_argument('--threads', type=int, default=0,
                   help='torch threads per job (default: cores // jobs, at most 8)')
    p.add_argument('--out', default=str(R.DEFAULT_OUT), help='results directory')
    p.add_argument('--name', default='world_model_eval',
                   help='basename of the summary CSV/PDF in --out')
    p.add_argument('--force', action='store_true', help='rescore cached results')
    p.add_argument('--snapshot', action='store_true',
                   help='copy the rolling checkpoint of each run that is still training '
                        'into --out, so it can be scored on the episodes that begin after '
                        'it; rerun once they exist')
    p.add_argument('--list', action='store_true',
                   help='show what would be scored and exit')
    args = p.parse_args(argv)
    if not 1 <= args.trail <= args.min_context <= args.context:
        p.error('need 1 <= --trail <= --min-context <= --context')
    if args.horizon < 1 or args.samples < 1 or args.windows < 1:
        p.error('--horizon, --samples and --windows must be positive')
    return args


def _settings(args) -> dict:
    return dict(windows=args.windows, context=args.context, horizon=args.horizon,
                min_context=args.min_context, samples=args.samples, trail=args.trail,
                batch=args.batch, seed=args.seed, bootstrap=args.bootstrap,
                action_check=not args.no_action_check)


def _same_scoring(a: dict, b: dict) -> bool:
    keys = set(a) | set(b)
    return all(a.get(k) == b.get(k) for k in keys if k != 'batch')


_APPLY_ONLY_OPTIONS = ('min_cwnd_change',)


def _compatible(run: R.Run, data: R.Run) -> str:
    if run.state != data.state:
        return f'state {run.state} != data run state {data.state}'
    if run.action != data.action:
        return f'action {run.action} != data run action {data.action}'
    from olympus.common.action_plugins import action_env

    def mapping(cfg):
        # Options that only round the applied cwnd do not change what an
        # action value means, so they may differ.
        options = json.loads(action_env(cfg)['SAO_ACTION_CONFIG'])
        return {k: v for k, v in options.items() if k not in _APPLY_ONLY_OPTIONS}

    if mapping(run.cfg) != mapping(data.cfg):
        return 'action-to-multiplier options differ from the data run'
    return ''


def _plan(args, settings, out_dir):
    """Return ``(jobs, cached results, skipped)``."""
    paths = [R.resolve_run(t) for t in args.runs] if args.runs else R.discover()
    data = data_index = data_eps = None
    if args.data_run:
        data_path = R.resolve_run(args.data_run)
        data_index = R.episode_index(data_path)
        data = R.load_run(data_path, data_index)
        if data.skip:
            raise SystemExit(f'--data-run {data.name}: {data.skip}')
        data_eps = R.latest_episodes(data_index, args.episodes)

    jobs, cached, skipped = [], [], []
    for path in paths:
        index = R.episode_index(path)
        run = R.load_run(path, index)
        if run.skip:
            skipped.append((run.name, run.skip))
            continue
        if args.snapshot:
            snap = R.take_snapshot(run, out_dir, index)
            if snap is not None:
                print(f'  snapshot {run.name} rolling checkpoint -> {snap.path}')
        if data is not None:
            reason = _compatible(run, data)
            if reason:
                skipped.append((run.name, reason))
                continue
        if data is not None and data.name != run.name:
            ckpts = R.checkpoints(run, out_dir)
            if args.checkpoints == 'latest':
                ckpts = ckpts[-1:]
            elif args.checkpoints != 'all':
                wanted = {w.strip() for w in args.checkpoints.split(',')}
                ckpts = [c for c in ckpts if c.tag in wanted or str(c.episode) in wanted]
            chosen = [(c, data_eps) for c in ckpts]
            source, source_index, source_run = data, data_index, data
        else:
            chosen = R.select(run, index, args.checkpoints, args.episodes,
                              args.min_episodes, out_dir)
            source, source_index, source_run = None, index, run
        if not chosen:
            reason = f'no checkpoint with >= {args.min_episodes} held-out episodes'
            if all(c.episode is None for c in R.checkpoints(run, out_dir)):
                reason += (' (only a rolling checkpoint, rewritten while it trains: rerun '
                           'with --snapshot, then again once episodes have run past it)')
            skipped.append((run.name, reason))
            continue
        state_dim = R.state_columns(source_index)
        # Another reward plugin's team reward is neither this model's target
        # nor a valid reward input, so it is treated as unknown.
        team_reward = source is None or source.reward == run.reward
        variants = [('', settings)]
        if args.by_flows:
            variants.append(('__by_flows', dict(settings, per_flows=args.by_flows)))
        for (ckpt, eps), (kind, job_settings) in (
                (c, v) for c in chosen for v in variants):
            suffix = f'__on_{source.name}' if source is not None else ''
            out = out_dir / run.name / f'{ckpt.tag}{kind}{suffix}.json'
            meta = dict(run=run.name, implementation=run.implementation, state=run.state,
                        action=run.action, reward=run.reward, checkpoint=ckpt.path,
                        checkpoint_tag=ckpt.tag, checkpoint_episode=ckpt.episode,
                        checkpoint_mtime=ckpt.mtime, team_reward=team_reward,
                        data_run=source.name if source is not None else None)
            if out.exists() and not args.force:
                try:
                    with open(out) as handle:
                        old = json.load(handle)
                    if (_same_scoring(old.get('settings', {}), job_settings)
                            and old.get('checkpoint_mtime') == ckpt.mtime
                            and old.get('team_reward', True) == team_reward
                            and old.get('episode_list') == eps):
                        cached.append(old)
                        continue
                except (OSError, ValueError):
                    pass
            jobs.append(dict(
                run=run, out=str(out), meta=dict(meta, episode_list=eps),
                spec=dict(
                    checkpoint=ckpt.path, implementation=run.implementation,
                    config=str(run.config_path), device=args.device,
                    state_dim=state_dim, max_agents=R.max_agents_of(run.cfg),
                    probe=source_run.probe, out=str(out), settings=job_settings,
                    meta=dict(meta, episode_list=eps),
                    episodes=[dict(episode=e,
                                   agents={str(a): p for a, p in
                                           source_index[e]['agents'].items()},
                                   team=source_index[e]['team'] if team_reward else None)
                              for e in eps])))
    return jobs, cached, skipped


def _history(out_dir: Path, results, settings):
    """Every cached checkpoint of the reported runs, scored with the same settings
    on the same data, so the learner-update pages need no rescoring."""
    keys = {(r['run'], r.get('data_run'), r.get('team_reward', True)) for r in results}
    seen = {(r['run'], r['checkpoint_tag'], r.get('data_run')) for r in results}
    history = list(results)
    for run in {k[0] for k in keys}:
        for path in sorted((out_dir / run).glob('*.json')):
            try:
                with open(path) as handle:
                    r = json.load(handle)
            except (OSError, ValueError):
                continue
            key = (r.get('run'), r.get('checkpoint_tag'), r.get('data_run'))
            if ('joint' not in r or key in seen
                    or (r.get('run'), r.get('data_run'), r.get('team_reward', True)) not in keys
                    or not _same_scoring(r.get('settings', {}), settings)):
                continue
            seen.add(key)
            history.append(r)
    return history


def _flow_history(out_dir: Path, results, settings):
    """Cached flow-count breakdowns for exactly the reported checkpoints."""
    out = []
    for r in results:
        suffix = f'__on_{r["data_run"]}' if r.get('data_run') else ''
        path = out_dir / r['run'] / f'{r["checkpoint_tag"]}__by_flows{suffix}.json'
        try:
            with open(path) as handle:
                old = json.load(handle)
        except (OSError, ValueError):
            continue
        same = {k: v for k, v in old.get('settings', {}).items() if k != 'per_flows'}
        if (_same_scoring(same, settings) and old.get('checkpoint_mtime') == r['checkpoint_mtime']
                and 'by_flows' in old):
            out.append(old)
    return out


def _run_job(job, threads):
    spec = dict(job['spec'], threads=threads)
    out = Path(job['out'])
    out.parent.mkdir(parents=True, exist_ok=True)
    spec_path = out.with_suffix('.spec.json')
    log_path = out.with_suffix('.log')
    with open(spec_path, 'w') as handle:
        json.dump(spec, handle)
    began = time.time()
    with open(log_path, 'w') as log:
        proc = subprocess.run(
            [sys.executable, '-m', 'olympus.world_model_eval.job', str(spec_path)],
            cwd=str(R.REPO), env=R.child_env(job['run'], threads),
            stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.time() - began
    if proc.returncode != 0 or not out.exists():
        with open(log_path) as handle:
            tail = [l.rstrip() for l in handle if 'Warning' not in l][-6:]
        return None, elapsed, f'exit {proc.returncode} (log {log_path}):\n      ' + \
            '\n      '.join(tail)
    spec_path.unlink()
    with open(out) as handle:
        return json.load(handle), elapsed, ''


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out).resolve()
    settings = _settings(args)
    jobs, cached, skipped = _plan(args, settings, out_dir)

    if not (jobs or cached or skipped):
        print(f'No resolved runs found under {R.MODELS_DIR}')
    for name, reason in skipped:
        print(f'  skip  {name}: {reason}')
    for result in cached:
        print(f'  cached {result["run"]} {result["checkpoint_tag"]}')
    for job in jobs:
        m = job['meta']
        eps = m['episode_list']
        where = f'on {m["data_run"]} ' if m['data_run'] else ''
        print(f'  score {m["run"]} {m["checkpoint_tag"]} ({m["implementation"]}, {m["state"]}) '
              f'{where}episodes {eps[0]}-{eps[-1]} (n={len(eps)})')
    if args.list or (not jobs and not cached):
        return 0

    jobs_n = max(1, min(args.jobs, len(jobs) or 1))
    threads = args.threads or max(1, min(8, (os.cpu_count() or 2) // jobs_n))
    results, failed = list(cached), []
    if jobs:
        print(f'\nscoring {len(jobs)} checkpoint(s), {jobs_n} at a time, {threads} threads each')
    with ThreadPoolExecutor(jobs_n) as pool:
        futures = {pool.submit(_run_job, job, threads): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            result, elapsed, error = future.result()
            label = f'[{done}/{len(jobs)}] {job["meta"]["run"]} {job["meta"]["checkpoint_tag"]}'
            if result is None:
                failed.append(job['meta']['run'])
                print(f'  {label} FAILED after {elapsed:.0f}s: {error}', flush=True)
                continue
            results.append(result)
            if 'by_flows' in result:
                parts = ', '.join(f'{k} flow{"s" * (k != "1")} {v["joint"]["skill_mean"]:+.2f}'
                                  for k, v in result['by_flows'].items())
                print(f'  {label} by flow count: joint skill {parts} ({elapsed:.0f}s)',
                      flush=True)
            else:
                print(f'  {label}: joint skill {result["joint"]["skill_mean"]:+.3f} '
                      f'({result["windows"]} windows, {elapsed:.0f}s)', flush=True)

    flow_results = [r for r in results if 'by_flows' in r]
    results = [r for r in results if 'joint' in r]
    if not results:
        return 1
    results.sort(key=lambda r: -(r['joint']['skill_mean'] if r['joint']['skill_mean']
                                 is not None else -9e9))
    print()
    head = report.latest(results)
    if len(head) < len(results):
        print(f'most-trained scored checkpoint of each run ({len(results)} checkpoints in '
              f'the CSV and the learner-update pages of the PDF):')
    print(report.table(head))
    by_run = report.curves(results)
    if by_run:
        budget = report.matched_budget(by_run)
        rows = sorted(((report.interpolate(rs, budget, lambda r: r['joint']['skill_mean']),
                        run) for (run, _), rs in by_run.items()),
                      key=lambda row: -(row[0] if row[0] is not None else -9e9))
        print(f'\njoint skill at a matched budget of {budget / 1000:.1f}k learner updates '
              '(interpolated between checkpoints):')
        for value, run in rows:
            print(f'  {run:28s} {"—" if value is None else f"{value:+.2f}"}')
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, pdf_path = out_dir / f'{args.name}.csv', out_dir / f'{args.name}.pdf'
    steps_path = out_dir / f'{args.name}_learner_updates.pdf'
    history = _history(out_dir, results, settings)
    flow_results = flow_results or _flow_history(out_dir, report.latest(results), settings)
    report.write_csv(results, csv_path)
    title = 'World-model forecast skill' + (f' on {args.data_run}' if args.data_run else '')
    report.write_pdf(results, pdf_path, title, history, flow_results)
    if flow_results:
        flows_path = out_dir / f'{args.name}_by_flows.pdf'
        print('\njoint skill by number of flows present (mean over h=1..H, 95% CI):')
        print(report.flows_table(flow_results))
        report.write_flows_csv(flow_results, out_dir / f'{args.name}_by_flows.csv')
        report.write_flows_pdf(flow_results, flows_path, title)
        print(f'skill by flow count: {flows_path}')
    if report.write_steps_pdf(history, steps_path, title):
        print(f'skill vs learner updates ({len(history)} scored checkpoints): {steps_path}')
    else:
        print('skill vs learner updates: score more checkpoints first '
              '(--checkpoints all) to plot it')
    print(f'\nJOINT = mean state skill over h=1..{args.horizon} of the imagination model '
          f'(0 = no better than persistence / trailing mean, 1 = perfect);\n'
          f'act = skill lost when the same actions are shuffled in time; local = '
          f'execution model; reward = team-reward forecast skill.')
    print(f'per-checkpoint JSON: {out_dir}/<run>/\nsummary: {csv_path}\nfigures: {pdf_path}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
