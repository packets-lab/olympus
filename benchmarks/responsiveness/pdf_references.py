"""Optional, clearly labelled PDF approximations for responsiveness CDFs."""

import json
from pathlib import Path

import numpy as np


METRICS = ('goodput', 'srtt', 'avg_rtt')
COLORS = {'cubic': '#0C5DA5', 'astraea': '#00B945', 'bbr3': '#FF9500'}


def draw_pdf_references(axes, output_root, measured, color_map=None):
    """Use archived curves only where a measured protocol/metric is absent."""
    path = Path(output_root) / 'pdf_reference_cdfs.json' if output_root else None
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text())
    if data.get('schema_version') != 1 or data.get('approximate') is not True:
        raise ValueError(f'Unsupported PDF reference artifact: {path}')
    used, unavailable, labels = {}, {}, []
    for key, reference in data['references'].items():
        label = reference['label']
        for ax, metric in zip(axes, METRICS):
            if (key, metric) in measured:
                continue
            curve = reference['metrics'].get(metric)
            if curve is None:
                unavailable.setdefault(key, []).append(metric)
                continue
            x, pct = np.asarray(curve['x']), np.asarray(curve['pct'])
            if (x.ndim != 1 or pct.shape != x.shape or len(x) < 2
                    or not np.isfinite(x).all() or not np.isfinite(pct).all()
                    or np.any(np.diff(x) < 0) or np.any(np.diff(pct) < -.01)
                    or np.any(pct < 0) or np.any(pct > 100)):
                raise ValueError(f'Invalid PDF reference curve: {path}: {key}/{metric}')
            ax.plot(x, pct, linestyle='--', linewidth=1.6,
                    color=(color_map or {}).get(key, COLORS.get(key)),
                    label=f'{label} (PDF approx.)')
            used.setdefault(key, []).append(metric)
        if key in used:
            labels.append(label)
    if not used:
        return {}
    note = 'Dashed references recovered approximately from PDFs: ' + ', '.join(labels) + '.'
    if 'bbr3' in unavailable:
        note += ' BBR3 measured RTT unavailable in source PDFs.'
    return {'pdf_reference_metrics': used, 'unavailable_reference_metrics': unavailable,
            'pdf_reference_source': str(path.resolve()), 'reference_note': note}
