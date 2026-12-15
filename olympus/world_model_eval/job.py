"""Score one checkpoint. Runs in a child process with the run's plugin env.

``python -m olympus.world_model_eval.job SPEC.json`` writes ``spec['out']``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml


def _parse(args):
    from olympus.common.action_plugins import load_action_module
    from olympus.world_model_eval.episodes import load_episode

    agents, team, state_dim, max_agents, probe = args
    plugin = load_action_module()
    return load_episode({int(a): p for a, p in agents.items()}, team, state_dim,
                        max_agents, plugin.from_multiplier, probe)


def main(spec_path: str) -> int:
    with open(spec_path) as handle:
        spec = json.load(handle)
    s = spec['settings']
    began = time.time()

    # Parse the CSVs before torch is imported so the pool forks cleanly.
    jobs = [(e['agents'], e['team'], spec['state_dim'], spec['max_agents'], spec['probe'])
            for e in spec['episodes']]
    workers = max(1, min(spec['threads'], 8))
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parsed = list(pool.map(_parse, jobs, chunksize=4))
    else:
        parsed = [_parse(j) for j in jobs]
    episodes = [e for e in parsed if e is not None]

    from olympus.world_model_eval.episodes import sample_windows
    windows = sample_windows(episodes, s['windows'], s['context'], s['horizon'],
                             s['min_context'], s['seed'], s.get('per_flows'))
    if windows is None:
        raise SystemExit('no valid forecast windows in the held-out episodes')

    import torch
    from olympus.world_model_eval import forecast, models

    torch.set_num_threads(spec['threads'])
    with open(spec['config']) as handle:
        cfg = yaml.safe_load(handle) or {}
    joint, local, info = models.load(cfg, spec['checkpoint'], spec['implementation'],
                                     spec['device'])
    if info['state_dim'] != spec['state_dim'] or info['max_agents'] != spec['max_agents']:
        raise SystemExit(f'checkpoint {info} does not match the episode layout')
    errors = forecast.score(joint, local, windows, s['context'], s['horizon'],
                            s['samples'], s['trail'], s['batch'], spec['device'], s['seed'],
                            action_check=s['action_check'])
    members = windows['members'].sum(-1)
    if s.get('per_flows'):
        # Stratified windows: only the per-flow-count breakdown is meaningful
        # (the pooled numbers would not follow the episodes' flow mix).
        summary = {'by_flows': forecast.summarize_groups(
            *errors, members, s['samples'], s['bootstrap'], s['seed']),
            'candidates_by_flows': windows['candidates_by_flows']}
    else:
        summary = forecast.summarize(*errors, s['samples'], s['bootstrap'], s['seed'])
    result = dict(spec['meta'])
    result.update(
        settings=s,
        learner_step=info['learner_step'],
        imagination_horizon=info['imagination_horizon'],
        episodes_used=len(episodes),
        episode_range=[min(e['episode'] for e in spec['episodes']),
                       max(e['episode'] for e in spec['episodes'])],
        windows=int(len(members)),
        candidate_windows=int(windows['candidates']),
        flows_per_window={str(k): int((members == k).sum()) for k in np.unique(members)},
        elapsed_s=round(time.time() - began, 1),
        **summary)
    tmp = spec['out'] + '.tmp'
    os.makedirs(os.path.dirname(spec['out']), exist_ok=True)
    with open(tmp, 'w') as handle:
        json.dump(result, handle, indent=1)
    os.replace(tmp, spec['out'])
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
