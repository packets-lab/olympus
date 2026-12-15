"""Mark low aggregate goodput directly on the RTT fairness curves."""

import math

from benchmarks.paper_style import finite


def utilization_options(cfg: dict) -> dict:
    capacity = float((cfg.get('benchmark') or {}).get('bandwidth_mbps', 100))
    fraction = float(cfg.get('rtt_underutilization_fraction', 0.90))
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError('bandwidth_mbps must be positive and finite')
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('rtt_underutilization_fraction must be in (0, 1]')
    return dict(capacity=capacity, threshold=capacity * fraction)


def mark_underutilization(ax, rows: list, suite: str, approach: str,
                         qmult: float, options: dict,
                         mean_key='goodput_ratio_total_mean', marker_size=14):
    """Put a red dot on each approach's curve at underused measured RTTs."""
    subset = sorted(
        (row for row in rows if row.get('suite') == suite
         and row.get('approach') == approach
         and finite(row.get('bdp_multiplier')) == float(qmult)),
        key=lambda row: finite(row.get('rtt_ms')))
    threshold = options['threshold']
    points = [
        (finite(row.get('rtt_ms')), finite(row.get(mean_key)))
        for row in subset
        if finite(row.get('mean_total_goodput_mbps')) < threshold
        and math.isfinite(finite(row.get('rtt_ms')))
        and math.isfinite(finite(row.get(mean_key)))
    ]
    if not points:
        return None
    label = f'Aggregate goodput $< {threshold:g}$ Mbps'
    if label in ax.get_legend_handles_labels()[1]:
        label = '_nolegend_'
    x, y = zip(*points)
    return ax.scatter(x, y, s=marker_size, marker='o', color='#D62728',
                      edgecolors='white', linewidths=0.35, zorder=5, label=label)
