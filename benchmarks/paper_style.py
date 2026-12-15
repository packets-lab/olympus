#!/usr/bin/env python3
"""Shared IFIP-2026 figure styling for the inter-/intra-RTT fairness plots.

This mirrors the ``core/plotting.py`` header from Mihai Mazilu's mininettestbed
so the Olympus reproductions look byte-for-byte like the paper figures: the
SciencePlots ``science`` style with LaTeX text, the same ``plot_points``
error-bar helper, and the paper's per-protocol colour/marker palette.
"""

import math
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', f'/tmp/matplotlib-{os.getuid()}')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import scienceplots  # noqa: F401,E402  (registers the 'science' style)


# --- Paper palette (from core/plotting.py) -------------------------------
LINEWIDTH = 0.30
ELINEWIDTH = 0.75
CAPTHICK = ELINEWIDTH
CAPSIZE = 2

COLORS_LEO = {
    'cubic': '#0C5DA5', 'orca': '#00B945', 'bbr3': '#FF9500',
    'sage': '#FF2C01', 'vivace': '#845B97', 'astraea': '#00B945',
    'vivace-uspace': '#845B97', 'bbr1': '#964B00', 'satcp': '#000000',
    'dreamer': '#845B97',
}
MARKERS_LEO = {
    'cubic': 'x', 'orca': '+', 'bbr3': '.', 'sage': '*', 'vivace': '4',
    'astraea': '2', 'vivace-uspace': '_', 'bbr1': '1', 'dreamer': 'D',
}

# Fallback cycle for approaches that do not name a paper protocol (e.g. two
# distinct Orca variants that must be told apart on the same axes).
PALETTE = ['#00B945', '#0C5DA5', '#FF9500', '#845B97', '#FF2C01', '#686868']
MARKERS = ['o', 's', '^', 'D', 'x', '+']


def use_science() -> None:
    """Activate the paper's SciencePlots style with LaTeX text rendering."""
    plt.style.use('science')
    plt.rcParams.update({
        'text.usetex': True,
        'font.size': 7.5,
        'legend.fontsize': 7,
    })


def _latex_escape(text: str) -> str:
    return str(text).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')


def style_for(approach_row: dict, index: int) -> tuple:
    """Return (color, marker, legend_label) for one configured approach.

    An approach may pin the paper look with ``protocol: orca`` (looks up the
    exact paper colour/marker) or override ``color``/``marker`` explicitly;
    otherwise it cycles the fallback palette.  The legend uses ``plot_label``.
    """
    protocol = str(approach_row.get('protocol', '')).strip().lower()
    color = approach_row.get('color') or COLORS_LEO.get(
        protocol, PALETTE[index % len(PALETTE)])
    marker = approach_row.get('marker') or MARKERS_LEO.get(
        protocol, MARKERS[index % len(MARKERS)])
    label = (approach_row.get('plot_label') or approach_row.get('data_folder')
             or approach_row.get('name') or protocol or f'approach {index}')
    return color, marker, _latex_escape(label)


def plot_points(ax, xvals, yvals, yerr, marker, color, label) -> None:
    """Error-bar series identical to the paper's ``core.plotting.plot_points``."""
    if not len(xvals):
        return
    _, caps, bars = ax.errorbar(
        xvals, yvals, yerr=yerr,
        marker=marker, linewidth=LINEWIDTH, elinewidth=ELINEWIDTH,
        capsize=CAPSIZE, capthick=CAPTHICK, color=color, label=label)
    for bar in bars:
        bar.set_alpha(0.5)
    for cap in caps:
        cap.set_alpha(0.5)


def plot_line_with_band(ax, xvals, yvals, yerr, color, label) -> None:
    """Draw a marker-free line with a translucent +/- one-sigma band."""
    if not len(xvals):
        return
    lower = [value - error for value, error in zip(yvals, yerr)]
    upper = [value + error for value, error in zip(yvals, yerr)]
    ax.plot(xvals, yvals, color=color, linewidth=0.9, label=label)
    ax.fill_between(
        xvals, lower, upper, color=color, alpha=0.16, linewidth=0,
        label='_nolegend_')


def top_legend(fig, ax, layout: dict, approach_cfg: dict) -> bool:
    """Draw the legend above the axes per a config ``legend_layout`` block.

    ``layout['columns']`` lists the legend columns, each a list of approach
    keys. Missing approaches are skipped. Entries not named (such as the
    under-utilisation marker) go at the end of the shortest column. Shorter
    columns are padded with blank slots so each column stays intact.
    ``fontsize`` defaults to 6.5. If the legend is wider than the axes, the
    figure is widened until the two match, so no space is left at the sides.
    Returns False when the axes have no legend entries.
    """
    from matplotlib.patches import Rectangle

    handles, labels = ax.get_legend_handles_labels()
    handles = [h[0] if isinstance(h, (list, tuple)) else h for h in handles]
    if not handles:
        return False
    by_label = dict(zip(labels, handles))
    columns, named = [], set()
    for keys in layout.get('columns') or []:
        column = []
        for key in keys:
            label = style_for(approach_cfg.get(key, {'plot_label': key}), 0)[2]
            if label in by_label and label not in named:
                column.append(label)
                named.add(label)
        if column:
            columns.append(column)
    extras = [label for label in labels if label not in named]
    if not columns:
        columns = [[]]
    for label in extras:
        shortest = min(len(column) for column in columns)
        target = [c for c in columns if len(c) == shortest][-1]
        target.append(label)
    height = max(len(column) for column in columns)
    blank = Rectangle((0, 0), 0, 0, fill=False, edgecolor='none', visible=False)
    flat_handles, flat_labels = [], []
    for column in columns:
        for label in column:
            flat_handles.append(by_label[label])
            flat_labels.append(label)
        for _ in range(height - len(column)):
            flat_handles.append(blank)
            flat_labels.append('')
    legend = fig.legend(
        flat_handles, flat_labels, ncol=len(columns),
        # Sit above the axes title, if there is one.
        loc='lower center', bbox_to_anchor=(0.5, 1.07 if ax.get_title() else 1.0),
        bbox_transform=ax.transAxes, frameon=False,
        fontsize=float(layout.get('fontsize', 6.5)),
        columnspacing=1.2, handlelength=1.8, handletextpad=0.5,
        borderaxespad=0.4)
    renderer = fig.canvas.get_renderer()
    legend_width = legend.get_window_extent(renderer).width
    axes_width = ax.get_window_extent(renderer).width
    if legend_width > axes_width > 0:
        # Axes width scales with figure width; the legend's does not.
        fig.set_figwidth(fig.get_figwidth() * legend_width / axes_width)
    return True


def save(fig, stem: Path) -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(stem) + '.pdf', dpi=1080, bbox_inches='tight')
    plt.close(fig)


def finite(value, default=math.nan) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default
