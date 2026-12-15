"""Additional plot views without changing the saved benchmark data."""

import json
import os
from pathlib import Path
import re


class PlotRows(list):
    """Rows for a model view, with an explicit missing-baseline notice."""

    def __init__(self, rows, baselines=()):
        super().__init__(rows)
        present = {row.get('approach') for row in self}
        self.missing_baselines = sorted(set(baselines) - present)
        self.note = ('Model only: Astraea numeric baseline data unavailable.'
                     if self.missing_baselines == ['astraea'] else
                     'Missing baseline data: ' + ', '.join(self.missing_baselines)
                     if self.missing_baselines else '')


def annotate_plot_view(fig, rows):
    if getattr(rows, 'note', ''):
        fig.text(0.5, -0.025, rows.note, ha='center', va='top', fontsize=7)


def record_plot_view(path, rows, reference_details=None):
    """Record which data contributed after a PDF has been saved successfully."""
    if not isinstance(rows, PlotRows):
        return
    path = Path(path)
    status_path = path.parent / 'aggregate_plot_status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    status[path.name] = {
        'approaches': sorted({row['approach'] for row in rows}),
        'missing_baselines': rows.missing_baselines,
        'note': rows.note,
    }
    if isinstance(reference_details, dict) and reference_details:
        entry = status[path.name]
        recovered = set(reference_details['pdf_reference_metrics'])
        entry['measured_approaches'] = entry['approaches']
        entry['approaches'] = sorted(set(entry['approaches']) | recovered)
        entry['missing_baselines'] = sorted(set(rows.missing_baselines) - recovered)
        entry['note'] = reference_details['reference_note']
        entry.update(reference_details)
    temporary = status_path.with_name(f'{status_path.name}.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(status, indent=2) + '\n')
    temporary.replace(status_path)


def save_plot_view(fig, stem, rows):
    from benchmarks.paper_style import save
    annotate_plot_view(fig, rows)
    save(fig, stem)
    record_plot_view(Path(str(stem) + '.pdf'), rows)


def latest_model_key(cfg: dict) -> str:
    """Select the newest run, preferring its final over episode snapshots."""
    candidates = []
    for approach in cfg.get('approaches') or []:
        if approach.get('kind', 'model') != 'model':
            continue
        key = str(approach.get('data_folder') or approach.get('name') or '')
        stamp = re.search(r'(\d{8}-\d{6})', key)
        if stamp:
            snapshot = re.search(r'_ep(\d+)$', key)
            # Registering an earlier checkpoint must not replace this run's
            # final checkpoint in latest_model or the latest plot view.
            episode = int(snapshot.group(1)) if snapshot else 0
            candidates.append((stamp.group(1), snapshot is None, episode, key))
    return max(candidates)[-1] if candidates else ''


def plot_views(cfg: dict, rows: list, figure_dir):
    """Add aggregate, named, per-model/baseline, and latest-model views."""
    model_root = figure_dir.parent
    if cfg.get('figure_subdir'):
        figure_dir = figure_dir / cfg['figure_subdir']
    all_rows = rows
    if cfg.get('plot_approaches') is not None:
        selected = set(cfg['plot_approaches'])
        rows = [row for row in rows if row.get('approach') in selected]
    if rows:
        yield figure_dir, rows
    present = {row.get('approach') for row in rows}
    for name, keys in (cfg.get('comparison_views') or {}).items():
        selected = set(keys)
        missing = selected - present
        if missing:
            print(f'[benchmarks] comparison {name!r} missing {sorted(missing)}; skipping')
            continue
        yield figure_dir / name, [
            row for row in rows if row.get('approach') in selected
        ]
    if cfg.get('per_model_plots', False):
        available = {row.get('approach') for row in all_rows}
        baselines = cfg.get('per_model_baselines', ['astraea'])
        for approach in cfg.get('approaches') or []:
            if approach.get('kind', 'model') != 'model':
                continue
            key = str(approach.get('data_folder') or approach.get('name') or '')
            if not key or key == 'astraea' or key not in available:
                continue
            view_rows = PlotRows([
                row for row in all_rows if row.get('approach') in {key, *baselines}
            ], baselines=baselines)
            if view_rows.note:
                print(f'[benchmarks] {key}: {view_rows.note} Saving model aggregates.')
            yield model_root / key, view_rows
    if not cfg.get('latest_model_plots', False):
        return
    key = latest_model_key(cfg)
    latest = [row for row in all_rows if row.get('approach') == key] if key else []
    if latest:
        selected = {key, *(cfg.get('latest_model_baselines') or [])}
        yield figure_dir / 'latest', PlotRows([
            row for row in all_rows if row.get('approach') in selected
        ], baselines=cfg.get('latest_model_baselines') or [])
    else:
        print(f'[benchmarks] latest model {key!r} has no results yet; skipping latest view')
