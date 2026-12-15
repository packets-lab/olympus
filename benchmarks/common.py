#!/usr/bin/env python3
"""Shared driver for the paper-faithful inter-/intra-RTT fairness benchmarks.

The two suites (``benchmarks/inter``, ``benchmarks/intra``) are
thin wrappers over this module: each supplies its own ``config.yaml`` and plot
callback and calls :func:`run` with its suite name.

The benchmarks are self-contained: every trial runs through
:mod:`benchmarks.runtime` (no orchestrator), and **both flows always run
the same protocol** — two kernel/Astraea/Orca flows, or two RL workers sharing
one checkpoint — exactly like the paper's setup.
"""

import argparse
import copy
import csv
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import runtime
from benchmarks.runtime import _as_bool
from olympus.common.bench_utils import (
    _append_csv,
    _approach_plot_label,
    _approach_selection_keys,
    _configured_approaches,
    _ensure_kernel_cc_available,
    _finite_float,
    _load_approach_runtime_config,
    _resolve_from,
    _restore_sudo_user_ownership,
    _safe_overwrite_dir,
    _slug,
    parallel_trials,
    _start_astraea_listener,
    _stop_astraea_listener,
    _validate_approach,
    _validate_unique_data_folders,
    _write_flow_plan,
    _write_rows,
)


FIELDS = [
    'suite', 'approach', 'data_folder', 'plot_label', 'kind', 'algorithm',
    'state', 'reward', 'training_environment', 'run', 'seed',
    'bandwidth_mbps', 'rtt_ms', 'flow1_rtt_ms', 'flow2_rtt_ms',
    'bdp_multiplier', 'queue_bytes', 'duration_s', 'first_flow_start_s',
    'second_flow_start_s', 'score_window_s',
    'mean_total_goodput_mbps', 'mean_jain_fairness',
    'mean_abs_fair_share_error_mbps', 'p95_abs_fair_share_error_mbps',
    'goodput_ratio_total_mean', 'goodput_ratio_total_std',
    'goodput_ratio_total_samples', 'goodput_ratio_total_sum',
    'goodput_ratio_total_sumsq',
    'delay_ratio_mean', 'delay_ratio_std', 'delay_ratio_samples',
    'norm_throughput_mean', 'norm_throughput_std',
    'norm_delay_mean', 'norm_delay_std',
    'retr_mbps_mean', 'retr_mbps_std',
    'goodput_source', 'flow_schedule_csv', 'state_logs', 'run_dir',
    'checkpoint', 'error',
]

SUMMARY_FIELDS = [
    'suite', 'approach', 'plot_label', 'bandwidth_mbps', 'rtt_ms', 'bdp_multiplier',
    'runs_completed', 'runs_expected', 'goodput_ratio_total_mean',
    'goodput_ratio_total_std', 'goodput_ratio_total_samples',
    'delay_ratio_mean', 'delay_ratio_std',
    'norm_throughput_mean', 'norm_throughput_std',
    'norm_delay_mean', 'norm_delay_std', 'retr_mbps_mean',
    'mean_jain_fairness', 'mean_total_goodput_mbps',
]

# Staggered N-flow fairness suite scored with the throughput fairness metric R_fair.
# Its extra columns are kept out of the other suites' CSVs so their existing
# metrics files keep their headers when a run resumes and appends to them.
# Suite name -> number of flows. Flows join every flow_stagger_s and all run to
# the end of the episode.
STAGGERED_SUITES = {'three_flow': 3, 'four_flow': 4, 'five_flow': 5,
                    'inter_five_flow': 5, 'inter_five_flow_inverse': 5}
THREE_FLOW_SUITE = 'three_flow'
# Staggered suites whose flows each keep their own base RTT instead of all
# sharing the swept one. A cell's RTT is the shortest flow's; in join order the
# flows sit flow_rtt_offsets_ms above it. The queue is 1 BDP of the longest
# flow RTT, as inter-RTT sizes it from its longer flow, so reordering the
# offsets changes only who joins first.
RTT_OFFSET_SUITES = {
    'inter_five_flow': [0, 20, 40, 60, 80],
    'inter_five_flow_inverse': [80, 60, 40, 20, 0],
}
# Per-flow results of an RTT-offset trial, ';'-joined in join order.
PER_FLOW_FIELDS = [
    'flow_rtts_ms', 'flow_start_s', 'flow_goodput_mbps', 'flow_delay_ratio',
]
R_FAIR_FIELDS = [
    'r_fair_mean', 'r_fair_std', 'r_fair_samples', 'one_minus_r_fair_mean',
]
STAGGERED_SUMMARY_FIELDS = [
    'one_minus_r_fair_mean', 'one_minus_r_fair_std', 'r_fair_mean',
    'norm_goodput_mean', 'norm_goodput_std',
]


def _fields(suite: str) -> list:
    if suite in RTT_OFFSET_SUITES:
        return FIELDS + R_FAIR_FIELDS + PER_FLOW_FIELDS
    return FIELDS + R_FAIR_FIELDS if suite in STAGGERED_SUITES else FIELDS


def _summary_fields(suite: str) -> list:
    return (SUMMARY_FIELDS + STAGGERED_SUMMARY_FIELDS
            if suite in STAGGERED_SUITES else SUMMARY_FIELDS)


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_config(path: str) -> dict:
    """Load a suite config, deep-merged onto its master config.

    A sub-config points at the master with ``approaches_config``; the master supplies the shared ``approaches`` list and the
    sub-config owns its full ``benchmark`` block.  Merging is recursive so a
    partial override keeps inherited keys.
    """
    path = os.path.abspath(path)
    with open(path) as handle:
        cfg = yaml.safe_load(handle) or {}
    parent_ref = cfg.pop('approaches_config', None)
    if not parent_ref:
        return cfg
    parent_path = (parent_ref if os.path.isabs(parent_ref)
                   else os.path.join(os.path.dirname(path), parent_ref))
    return _deep_merge(_load_config(parent_path), cfg)


def _bench_cfg(cfg: dict) -> dict:
    bench = dict(cfg.get('benchmark') or {})
    bench.setdefault('bandwidth_mbps', 100)
    bench.setdefault('rtt_ms_values', list(range(20, 201, 20)))
    bench.setdefault('runs_per_cell', 5)
    bench.setdefault('duration_s', 200)
    bench.setdefault('first_flow_start_s', 0)
    bench.setdefault('second_flow_start_s', 50)
    bench.setdefault('score_window_s', 100)
    bench.setdefault('measure_interval_s', 1.0)
    bench.setdefault('n_parallel', 10)
    bench.setdefault('kernel_cport_base', 55000)
    bench.setdefault('deterministic_inference', True)
    bench.setdefault('inter_rtt', {})
    bench.setdefault('intra_rtt', {})
    inter = dict(bench['inter_rtt'] or {})
    intra = dict(bench['intra_rtt'] or {})
    inter.setdefault('fixed_flow_rtt_ms', 20)
    inter.setdefault('bdp_multipliers', [1])
    intra.setdefault('bdp_multipliers', [1])
    bench['inter_rtt'] = inter
    bench['intra_rtt'] = intra
    efficiency = dict(bench.get('efficiency') or {})
    efficiency.setdefault('bdp_multipliers', [1])
    efficiency.setdefault('flows', 4)
    efficiency.setdefault('flow_stagger_s', 25)
    efficiency.setdefault('flow_duration_s', 125)
    bench['efficiency'] = efficiency
    bandwidth = dict(bench.get('bandwidth') or {})
    bandwidth.setdefault('bdp_multipliers', [1])
    bench['bandwidth'] = bandwidth
    for name, flows in STAGGERED_SUITES.items():
        block = dict(bench.get(name) or {})
        block.setdefault('bdp_multipliers', [1])
        block.setdefault('flows', flows)
        block.setdefault('flow_stagger_s', 20)
        if name in RTT_OFFSET_SUITES:
            offsets = [float(value) for value in block.setdefault(
                'flow_rtt_offsets_ms', RTT_OFFSET_SUITES[name])]
            if len(offsets) != int(block['flows']) or min(offsets) != 0:
                raise ValueError(
                    f'{name}: flow_rtt_offsets_ms needs one offset per flow '
                    f'({block["flows"]}), the smallest 0 so that the cell RTT '
                    'is the shortest flow RTT')
            block['flow_rtt_offsets_ms'] = offsets
        bench[name] = block
    for suite in ('inter_rtt', 'intra_rtt', 'efficiency', 'bandwidth',
                  *STAGGERED_SUITES):
        if [float(value) for value in bench[suite]['bdp_multipliers']] != [1.0]:
            raise ValueError(f'{suite} benchmarks support only a 1 BDP queue')
    return bench


def _flow_plan(bench: dict, suite: str) -> list:
    duration = float(bench['duration_s'])
    if suite == 'efficiency':
        eff = bench['efficiency']
        stagger = float(eff['flow_stagger_s'])
        flow_duration = float(eff['flow_duration_s'])
        return [
            {'flow': index + 1, 'start': index * stagger,
             'duration': flow_duration,
             'end': min(duration, index * stagger + flow_duration)}
            for index in range(int(eff['flows']))
        ]
    if suite in STAGGERED_SUITES:
        # Flows join every flow_stagger_s and all run to the end, so the
        # score window (the last score_window_s) sees every flow together.
        plan = bench[suite]
        stagger = float(plan['flow_stagger_s'])
        last_join = (int(plan['flows']) - 1) * stagger
        window = float(bench.get('score_window_s', duration))
        if last_join > duration - window:
            raise ValueError(
                f'{suite}: the last flow joins at {last_join:g} s, inside the '
                f'final {window:g} s score window of a {duration:g} s episode')
        return [
            {'flow': index + 1, 'start': index * stagger,
             'duration': max(1.0, duration - index * stagger),
             'end': duration}
            for index in range(int(plan['flows']))
        ]
    starts = [float(bench['first_flow_start_s']),
              float(bench['second_flow_start_s'])]
    return [
        {'flow': index + 1, 'start': start,
         'duration': max(1.0, duration - start), 'end': duration}
        for index, start in enumerate(starts)
    ]


def _suite_rtts(bench: dict, suite: str) -> list:
    """The RTT of each cell (an RTT-offset suite's shortest flow RTT)."""
    return list(bench['rtt_ms_values'])


def _flow_rtts(suite: str, rtt_ms: float, bench: dict, n_flows: int) -> list:
    if suite in RTT_OFFSET_SUITES:
        return [float(rtt_ms) + offset
                for offset in bench[suite]['flow_rtt_offsets_ms']]
    if suite == 'inter_rtt':
        return [float(bench['inter_rtt']['fixed_flow_rtt_ms']), float(rtt_ms)]
    return [float(rtt_ms)] * int(n_flows)


def _queue_bytes(bandwidth_mbps: float, joining_rtt_ms: float,
                 bdp_multiplier: float) -> int:
    # The paper sizes the queue from the joining flow's BDP.  Mbps follows the
    # authors' implementation (Mi bits/s), keeping comparisons byte-identical.
    bdp = bandwidth_mbps * (2 ** 20) * joining_rtt_ms * 1e-3 / 8
    return max(int(float(bdp_multiplier) * bdp), 1500)


def _seed(suite: str, qmult: float, rtt_ms: float, run: int) -> int:
    suite_offset = {'intra_rtt': 1_000_000, 'efficiency': 2_000_000,
                    'three_flow': 9_000_000, 'four_flow': 10_000_000,
                    'five_flow': 11_000_000, 'inter_five_flow': 12_000_000,
                    'inter_five_flow_inverse': 13_000_000}.get(suite, 0)
    return suite_offset + int(round(qmult * 1000)) * 10_000 + int(round(rtt_ms)) * 10 + int(run)


def _trial_key(row: dict) -> tuple:
    try:
        key = (
            str(row.get('suite')),
            float(row.get('bdp_multiplier')),
            float(row.get('rtt_ms')),
            int(float(row.get('run'))),
        )
        if row.get('suite') == 'bandwidth':
            key += (float(row['bandwidth_mbps']),)
        return key
    except (KeyError, TypeError, ValueError):
        return ()


def _case_key(case: dict) -> tuple:
    return _trial_key({
        'suite': case['suite'], 'bdp_multiplier': case['qmult'],
        'rtt_ms': case['rtt'], 'run': case['run'],
        'bandwidth_mbps': case.get('bandwidth_mbps'),
    })


def _complete(row: dict) -> bool:
    if str(row.get('error', '')).strip():
        return False
    return _finite_float(row.get('goodput_ratio_total_samples'), 0.0) > 0


def _read_rows(path: str) -> list:
    if not os.path.isfile(path):
        return []
    with open(path, newline='') as handle:
        return list(csv.DictReader(handle))


def _cases(bench: dict, suite: str) -> list:
    cases = []
    bandwidths = (bench['bandwidth_mbps_values']
                  if suite == 'bandwidth' else [None])
    for qmult in bench[suite]['bdp_multipliers']:
        for bandwidth in bandwidths:
            for rtt in _suite_rtts(bench, suite):
                for run in range(1, int(bench['runs_per_cell']) + 1):
                    case = {
                        'suite': suite,
                        'qmult': float(qmult),
                        'rtt': float(rtt),
                        'run': run,
                        'seed': _seed(suite, float(qmult), float(rtt), run),
                    }
                    if bandwidth is not None:
                        case['bandwidth_mbps'] = float(bandwidth)
                        case['seed'] += 3_000_000 + int(round(float(bandwidth))) * 1000
                    cases.append(case)
    return cases


def _run_trial(instance_id: int, approach: dict, bench: dict,
               base_cfg: dict, checkpoint: str, listener_bin: str,
               python_bin: str, case: dict, run_dir: str,
               flow_schedule_csv: str) -> dict:
    suite = case['suite']
    rtt = float(case['rtt'])
    qmult = float(case['qmult'])
    run = int(case['run'])
    seed = int(case['seed'])
    bw = float(case.get('bandwidth_mbps', bench['bandwidth_mbps']))
    bench = dict(bench, bandwidth_mbps=bw)
    flow_plan = _flow_plan(bench, suite)
    per_flow_delays = _flow_rtts(suite, rtt, bench, len(flow_plan))
    f1_rtt, f2_rtt = per_flow_delays[0], per_flow_delays[-1]
    queue_rtt = (max(per_flow_delays) if suite in RTT_OFFSET_SUITES
                 else f2_rtt)
    qsize = _queue_bytes(bw, queue_rtt, qmult)
    kind = str(approach.get('kind', 'model')).lower()
    kernel_cport = int(bench.get('kernel_cport_base', 55000)) + int(instance_id) * 100
    metrics = {}
    error = ''
    state_logs = []
    flows = []

    try:
        if kind in ('kernel', 'astraea'):
            cc_algo = ('astraea' if kind == 'astraea'
                       else str(approach['kernel_cc']))
            flows, metrics, error = runtime.run_kernel_trial(
                cc_algo, bench, flow_plan, kernel_cport, instance_id,
                run_dir, qsize, qmult, per_flow_delays)
        elif kind == 'orca':
            flows, metrics, error = runtime.run_orca_paper_trial(
                approach, bench, flow_plan, kernel_cport, instance_id,
                run_dir, qsize, qmult, per_flow_delays)
        else:
            cfg = runtime.prepare_model_cfg(
                base_cfg, approach, checkpoint, run_dir)
            flows, metrics, error, state_logs = runtime.run_model_trial(
                cfg, approach, checkpoint, bench, flow_plan, instance_id,
                run_dir, qsize, qmult, per_flow_delays, listener_bin,
                python_bin, env_name=f'paper_{suite}')
    except Exception as exc:
        error = f'{exc}\n{traceback.format_exc()}'

    if not error and suite in ('inter_rtt', 'intra_rtt', *STAGGERED_SUITES):
        metrics.update(runtime.iperf_delay_ratio_stats(
            run_dir, flow_plan, per_flow_delays, bench))
    if not error and suite in STAGGERED_SUITES:
        metrics.update(runtime.r_fair_stats(flows, flow_plan, bench))
    if not error and suite in RTT_OFFSET_SUITES:
        metrics.update(runtime.per_flow_stats(
            flows, flow_plan, per_flow_delays, run_dir, bench))
    if not error and suite == 'efficiency':
        metrics.update(runtime.efficiency_stats(
            flows, flow_plan, bench, rtt, run_dir, state_logs=state_logs))

    # benchmark.plot_episodes: false drops the per-run PDFs only.
    if flows and _as_bool(bench.get('plot_episodes', True), True):
        try:
            from benchmarks.plot_run import plot_run
            plot_run(run_dir)
        except Exception as exc:
            print(f'[paper_bench] per-run plot failed: {exc}', flush=True)

    row = {
        'suite': suite,
        'approach': approach['_label'],
        'data_folder': approach['_label'],
        'plot_label': _approach_plot_label(approach),
        'kind': kind,
        'algorithm': approach.get('algorithm', ''),
        'state': approach.get('state', ''),
        'reward': approach.get('reward', ''),
        'training_environment': approach.get('environment', ''),
        'run': run,
        'seed': seed,
        'bandwidth_mbps': bw,
        'rtt_ms': rtt,
        'flow1_rtt_ms': f1_rtt,
        'flow2_rtt_ms': f2_rtt,
        'bdp_multiplier': qmult,
        'queue_bytes': qsize,
        'duration_s': int(bench['duration_s']),
        'first_flow_start_s': float(bench['first_flow_start_s']),
        'second_flow_start_s': float(bench['second_flow_start_s']),
        'score_window_s': float(bench['score_window_s']),
        'flow_schedule_csv': flow_schedule_csv,
        'state_logs': ';'.join(state_logs),
        'run_dir': run_dir,
        'checkpoint': checkpoint,
        'error': error,
    }
    row.update(metrics)
    for field in _fields(suite):
        row.setdefault(field, '')
    return row


def _worker(instance_id: int, work_q, result_q, approach: dict, bench: dict,
            base_cfg: dict, checkpoint: str, listener_bin: str,
            python_bin: str) -> None:
    while True:
        item = work_q.get()
        if item is None:
            return
        case, run_dir, flow_schedule_csv = item
        result_q.put(_run_trial(
            instance_id, approach, bench, base_cfg, checkpoint, listener_bin,
            python_bin, case, run_dir, flow_schedule_csv))


def _approach_rows(approach: dict, bench: dict, cases: list,
                   output_root: str, base_cfg: dict, checkpoint: str,
                   listener_bin: str, python_bin: str) -> list:
    approach_dir = os.path.join(output_root, approach['_label'])
    os.makedirs(approach_dir, exist_ok=True)
    metrics_path = os.path.join(approach_dir, 'metrics.csv')
    fields = _fields(cases[0]['suite'])
    previous_list = _read_rows(metrics_path)
    previous = {_trial_key(row): row for row in previous_list if _trial_key(row)}
    wanted = {_case_key(case) for case in cases}
    rows = {key: row for key, row in previous.items()
            if key in wanted and _complete(row)}
    preserved = [row for row in previous_list if _trial_key(row) not in wanted]
    missing = [case for case in cases if _case_key(case) not in rows]
    if not missing:
        return [rows[key] for key in sorted(rows)]

    with open(os.path.join(approach_dir, 'run_meta.json'), 'w') as handle:
        json.dump({
            'paper': 'An Experimental Study of Congestion Control in LEO Satellite Networks',
            'approach': {k: v for k, v in approach.items() if not k.startswith('_')},
            'benchmark': bench,
            'checkpoint': checkpoint,
        }, handle, indent=2)

    work_q = multiprocessing.Queue()
    result_q = multiprocessing.Queue()
    flow_plan = _flow_plan(bench, cases[0]['suite'])
    for case in missing:
        parts = [approach_dir, case['suite'], f'q{case["qmult"]:g}']
        if case.get('bandwidth_mbps') is not None:
            parts.append(f'bw{case["bandwidth_mbps"]:g}')
        run_dir = os.path.join(*parts, f'rtt{case["rtt"]:g}', f'run{case["run"]}')
        _safe_overwrite_dir(run_dir, approach_dir)
        flow_schedule_csv = _write_flow_plan(run_dir, flow_plan)
        work_q.put((case, run_dir, flow_schedule_csv))

    n_parallel = parallel_trials(bench, len(flow_plan), len(missing))
    print(f'[paper_bench] {approach["_label"]}: {n_parallel} trials at once, '
          f'{len(flow_plan)} flows each ({n_parallel * len(flow_plan)} flows live)',
          flush=True)
    for _ in range(n_parallel):
        work_q.put(None)
    astraea_handle = None
    if str(approach.get('kind', '')).lower() == 'astraea':
        astraea_handle = _start_astraea_listener(
            approach, bench, approach_dir)
    # instance_offset moves this run's Mininet prefix (i<id>), iperf port and
    # cport range (cport_base + 100 * id) off the instance ids a concurrent
    # training run uses (0 .. n_parallel - 1). Default 0 keeps existing layouts.
    instance_offset = int(bench.get('instance_offset', 0) or 0)
    processes = [
        multiprocessing.Process(
            target=_worker,
            args=(instance_offset + slot, work_q, result_q, approach, bench,
                  base_cfg, checkpoint, listener_bin, python_bin),
            daemon=True)
        for slot in range(n_parallel)
    ]
    for process in processes:
        process.start()
    try:
        for completed in range(1, len(missing) + 1):
            row = result_q.get()
            rows[_trial_key(row)] = row
            _append_csv(metrics_path, fields, row)
            status = 'failed' if row['error'] else 'done'
            bandwidth_label = (f'BW={float(row["bandwidth_mbps"]):g} Mbps '
                               if row['suite'] == 'bandwidth' else '')
            print(
                f'[paper_bench] {approach["_label"]} {row["suite"]} '
                f'{bandwidth_label}'
                f'q={float(row["bdp_multiplier"]):g} RTT={float(row["rtt_ms"]):g} '
                f'run={row["run"]} {status} ({completed}/{len(missing)})',
                flush=True)
    finally:
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        _stop_astraea_listener(astraea_handle)
    ordered = [rows[key] for key in sorted(rows)]
    _write_rows(metrics_path, fields, preserved + ordered)
    _restore_sudo_user_ownership(approach_dir)
    return ordered


def _pooled_ratio(rows: list) -> tuple:
    count = 0
    total = 0.0
    sumsq = 0.0
    for row in rows:
        n = _finite_float(row.get('goodput_ratio_total_samples'))
        s = _finite_float(row.get('goodput_ratio_total_sum'))
        q = _finite_float(row.get('goodput_ratio_total_sumsq'))
        if not all(math.isfinite(v) for v in (n, s, q)) or n <= 0:
            continue
        count += int(n)
        total += s
        sumsq += q
    if count <= 0:
        return math.nan, math.nan, 0
    mean = total / count
    variance = max(0.0, (sumsq - total * total / count) / (count - 1)) if count > 1 else 0.0
    return mean, math.sqrt(variance), count


def _mean_std(rows: list, key: str) -> tuple:
    values = np.asarray([_finite_float(row.get(key)) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return math.nan, math.nan
    return float(np.mean(values)), float(np.std(values, ddof=1) if values.size > 1 else 0.0)


def _norm_goodput(row: dict) -> float:
    """A trial's mean aggregate goodput as a fraction of its link rate."""
    total = _finite_float(row.get('mean_total_goodput_mbps'))
    link = _finite_float(row.get('bandwidth_mbps'))
    return total / link if math.isfinite(link) and link > 0 else math.nan


def _summaries(rows: list, bench: dict) -> list:
    complete = []
    intra_plan = (
        _flow_plan(bench, 'intra_rtt')
        if any(row.get('suite') == 'intra_rtt' for row in rows)
        else []
    )
    for source in rows:
        if not _complete(source):
            continue
        row = dict(source)
        if (row.get('suite') == 'intra_rtt'
                and not math.isfinite(_finite_float(row.get('delay_ratio_mean')))):
            row.update(runtime.iperf_delay_ratio_stats(
                str(row.get('run_dir') or ''), intra_plan,
                _finite_float(row.get('rtt_ms')), bench))
        complete.append(row)
    output = []
    groups = sorted({
        (row['suite'], row['approach'], float(row['bdp_multiplier']),
         float(row['rtt_ms']),
         float(row['bandwidth_mbps']) if row['suite'] == 'bandwidth' else None)
        for row in complete
    })
    for suite, approach, qmult, rtt, bandwidth in groups:
        subset = [row for row in complete
                  if row['suite'] == suite and row['approach'] == approach
                  and float(row['bdp_multiplier']) == qmult
                  and float(row['rtt_ms']) == rtt
                  and (bandwidth is None or float(row['bandwidth_mbps']) == bandwidth)]
        mean, std, samples = _pooled_ratio(subset)
        if suite == 'bandwidth':
            # Each trial has equal weight; variability describes the five
            # independent runs, rather than their within-run time samples.
            mean, std = _mean_std(subset, 'goodput_ratio_total_mean')
        jain = np.asarray([_finite_float(row.get('mean_jain_fairness'))
                           for row in subset], dtype=float)
        total = np.asarray([_finite_float(row.get('mean_total_goodput_mbps'))
                            for row in subset], dtype=float)
        jain = jain[np.isfinite(jain)]
        total = total[np.isfinite(total)]
        delay_mean, delay_std = _mean_std(subset, 'delay_ratio_mean')
        norm_throughput_mean, norm_throughput_std = _mean_std(
            subset, 'norm_throughput_mean')
        norm_delay_mean, norm_delay_std = _mean_std(
            subset, 'norm_delay_mean')
        retr_mbps_mean, _ = _mean_std(subset, 'retr_mbps_mean')
        # Each run's mean over its scored seconds; the spread is between runs.
        one_minus_r_fair_mean, one_minus_r_fair_std = _mean_std(
            subset, 'one_minus_r_fair_mean')
        r_fair_mean, _ = _mean_std(subset, 'r_fair_mean')
        # Each run's mean aggregate goodput over its scored seconds, as a
        # fraction of the link; the spread is between runs.
        norm_goodput_mean, norm_goodput_std = _mean_std(
            [{'value': _norm_goodput(row)} for row in subset], 'value')
        output.append({
            'suite': suite,
            'approach': approach,
            'plot_label': subset[0].get('plot_label') or approach,
            'bandwidth_mbps': _finite_float(
                subset[0].get('bandwidth_mbps'), bench.get('bandwidth_mbps', 100)),
            'rtt_ms': rtt,
            'bdp_multiplier': qmult,
            'runs_completed': len(subset),
            'runs_expected': int(bench['runs_per_cell']),
            'goodput_ratio_total_mean': mean,
            'goodput_ratio_total_std': std,
            'goodput_ratio_total_samples': samples,
            'delay_ratio_mean': delay_mean,
            'delay_ratio_std': delay_std,
            'norm_throughput_mean': norm_throughput_mean,
            'norm_throughput_std': norm_throughput_std,
            'norm_delay_mean': norm_delay_mean,
            'norm_delay_std': norm_delay_std,
            'retr_mbps_mean': retr_mbps_mean,
            'mean_jain_fairness': float(np.mean(jain)) if jain.size else math.nan,
            'mean_total_goodput_mbps': float(np.mean(total)) if total.size else math.nan,
            'one_minus_r_fair_mean': one_minus_r_fair_mean,
            'one_minus_r_fair_std': one_minus_r_fair_std,
            'r_fair_mean': r_fair_mean,
            'norm_goodput_mean': norm_goodput_mean,
            'norm_goodput_std': norm_goodput_std,
        })
    return output


def _collect_output_rows(output_root: str) -> list:
    collected = []
    root = Path(output_root)
    if not root.exists():
        return collected
    for child in root.iterdir():
        if child.is_dir():
            collected.extend(_read_rows(str(child / 'metrics.csv')))
    return collected


def _write_root_outputs(output_root: str, bench: dict) -> list:
    collected = _collect_output_rows(output_root)
    suite = next((row['suite'] for row in collected
                  if row.get('suite') in STAGGERED_SUITES), '')
    _write_rows(os.path.join(output_root, 'metrics.csv'), _fields(suite),
                collected)
    _write_rows(os.path.join(output_root, 'summary.csv'),
                _summary_fields(suite), _summaries(collected, bench))
    return collected


def _read_sysctl(name: str) -> str:
    result = subprocess.run(
        ['sysctl', '-n', name], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _set_sysctl(name: str, value: str) -> None:
    subprocess.run(
        ['sysctl', '-w', f'{name}={value}'], check=True,
        stdout=subprocess.DEVNULL)


def _configure_tcp_buffers(bench: dict, suite: str) -> dict:
    """Raise TCP autotuning maxima using the authors' 22x multiplier."""
    bw = (max(float(value) for value in bench['bandwidth_mbps_values'])
          if suite == 'bandwidth' else float(bench['bandwidth_mbps']))
    rtts = list(bench['rtt_ms_values'])
    if suite in RTT_OFFSET_SUITES:
        rtts = [max(float(value) for value in rtts)
                + max(bench[suite]['flow_rtt_offsets_ms'])]
    max_rtt = max(float(value) for value in rtts)
    max_qmult = max(float(value) for value in bench[suite]['bdp_multipliers'])
    bdp = bw * (2 ** 20) * max_rtt * 1e-3 / 8
    qsize = _queue_bytes(bw, max_rtt, max_qmult)
    maximum = int(float(bench.get('tcp_buffer_multiplier', 22)) * (bdp + qsize))
    previous = {
        'net.ipv4.tcp_rmem': _read_sysctl('net.ipv4.tcp_rmem'),
        'net.ipv4.tcp_wmem': _read_sysctl('net.ipv4.tcp_wmem'),
    }
    try:
        _set_sysctl('net.ipv4.tcp_rmem', f'10240 87380 {maximum}')
        _set_sysctl('net.ipv4.tcp_wmem', f'10240 87380 {maximum}')
    except Exception:
        _restore_tcp_buffers(previous)
        raise
    print(f'[paper_bench] TCP buffer autotuning max={maximum} bytes', flush=True)
    return previous


def _restore_tcp_buffers(previous: dict) -> None:
    for name, value in previous.items():
        try:
            _set_sysctl(name, value)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f'[paper_bench] failed to restore {name}: {exc}', flush=True)


def _active_approaches(cfg: dict, selected: set, include_disabled: bool) -> list:
    approaches = _configured_approaches(cfg, selected or None)
    return [approach for approach in approaches
            if include_disabled or _as_bool(approach.get('enabled', True), True)]


def run(config_path: str, suite: str, plot_fn, argv=None) -> int:
    """Drive one fairness suite end to end.

    ``suite`` selects the inter-/intra-RTT, efficiency, or bandwidth matrix.
    ``plot_fn(config_path)`` renders figures from the aggregated summary.
    """
    parser = argparse.ArgumentParser(
        description=f'Run the IFIP 2026 {suite} fairness benchmark.')
    parser.add_argument('--config', default=config_path)
    parser.add_argument('--approach', action='append', default=[])
    parser.add_argument('--include-disabled', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args(argv)

    config_path = os.path.abspath(args.config)
    cfg = _load_config(config_path)
    bench = _bench_cfg(cfg)
    selected = {_slug(value) for value in args.approach}
    approaches = _active_approaches(cfg, selected, args.include_disabled)
    _validate_unique_data_folders(approaches)
    if selected and not approaches:
        available = sorted({key for raw in cfg.get('approaches', [])
                            for key in _approach_selection_keys(raw)})
        raise SystemExit('no enabled requested approaches; available: '
                         + ', '.join(available))

    output_root = str(cfg.get('output_root', 'data'))
    if not os.path.isabs(output_root):
        output_root = os.path.abspath(os.path.join(
            os.path.dirname(config_path), output_root))
    os.makedirs(output_root, exist_ok=True)
    cases = _cases(bench, suite)
    print(f'[paper_bench] suite={suite} output={output_root}', flush=True)
    print(f'[paper_bench] cases_per_approach={len(cases)} '
          f'approaches={[a["_label"] for a in approaches]}', flush=True)
    disabled = [raw.get('data_folder') or raw.get('name')
                for raw in cfg.get('approaches', [])
                if not _as_bool(raw.get('enabled', True), True)]
    if disabled and not args.include_disabled:
        print('[paper_bench] disabled (awaiting checkpoint): '
              + ', '.join(str(value) for value in disabled), flush=True)

    if args.plot_only:
        _write_root_outputs(output_root, bench)
        return plot_fn(config_path)

    if args.dry_run:
        for approach in approaches:
            _validate_approach(approach)
            base_cfg, config = _load_approach_runtime_config(approach, config_path)
            kind = str(approach.get('kind', 'model')).lower()
            checkpoint = approach.get('checkpoint', '')
            if kind not in ('kernel', 'astraea', 'orca'):
                resolved = _resolve_from(os.path.dirname(config_path), checkpoint)
                if not os.path.isfile(resolved):
                    raise SystemExit(f'checkpoint missing for {approach["_label"]}: {resolved}')
            print(f'[paper_bench] dry-run {approach["_label"]}: '
                  f'{len(cases)} trials' + (f' config={config}' if config else ''),
                  flush=True)
        flows = len(_flow_plan(bench, suite))
        at_once = parallel_trials(bench, flows, len(cases))
        print(f'[paper_bench] dry-run parallelism: {at_once} trials at once, '
              f'{flows} flows each ({at_once * flows} flows live)', flush=True)
        return 0

    failures = 0
    previous_tcp_buffers = {}
    try:
        previous_tcp_buffers = _configure_tcp_buffers(bench, suite)
        for approach in approaches:
            _validate_approach(approach)
            _ensure_kernel_cc_available(approach)
            kind = str(approach.get('kind', 'model')).lower()
            base_cfg, _ = _load_approach_runtime_config(approach, config_path)
            checkpoint = ''
            if kind not in ('kernel', 'astraea', 'orca'):
                checkpoint = _resolve_from(
                    os.path.dirname(config_path), str(approach['checkpoint']))
                if not os.path.isfile(checkpoint):
                    raise SystemExit(
                        f'checkpoint missing for {approach["_label"]}: {checkpoint}')
            paths = base_cfg.get('paths', {}) or {}
            listener_bin = (runtime.resolve_repo_path(paths['listener'])
                            if 'listener' in paths else '')
            python_bin = (runtime.resolve_repo_path(paths['py'])
                          if 'py' in paths else '')
            rows = _approach_rows(
                approach, bench, cases, output_root, base_cfg, checkpoint,
                listener_bin, python_bin)
            failures += sum(not _complete(row) for row in rows)
            _write_root_outputs(output_root, bench)
            runtime.final_cleanup()
    finally:
        if previous_tcp_buffers:
            _restore_tcp_buffers(previous_tcp_buffers)
        _restore_sudo_user_ownership(output_root)

    _write_root_outputs(output_root, bench)
    try:
        # benchmark.plots: false drops the aggregate figures; per-run PDFs
        # follow benchmark.plot_episodes.
        plot_result = (plot_fn(config_path)
                       if _as_bool(bench.get('plots', True), True) else 0)
    finally:
        # Plot directories are created after the runner's earlier ownership
        # restoration, so restore them too for non-root plot regeneration.
        _restore_sudo_user_ownership(output_root)
    if plot_result:
        print('[paper_bench] aggregate plotting failed; regenerate with --plot-only', flush=True)
        return 1
    if failures:
        print(f'[paper_bench] {failures} trial(s) failed; rerun to resume', flush=True)
        return 1
    return 0
