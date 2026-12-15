"""Recover explicitly approximate CDF references from retained vector PDFs.

Recovery requires PyMuPDF; normal plotting only reads the resulting JSON.
The output is deliberately separate from measured metrics.csv files.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


COLORS = {'astraea': '#00B945', 'cubic': '#0C5DA5'}


def _rgb(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))


def _axes(page):
    drawings = page.get_drawings()
    backgrounds = [
        (i, d['items'][0][1]) for i, d in enumerate(drawings)
        if len(d['items']) == 1 and d['items'][0][0] == 're'
        and d['color'] is None and d['rect'].width > 200
        and 80 < d['rect'].height < page.rect.height - 20
    ]
    return [(rect, drawings[i:(backgrounds[n + 1][0]
                             if n + 1 < len(backgrounds) else len(drawings))])
            for n, (i, rect) in enumerate(backgrounds)]


def _axis_maps(page, rect, drawings):
    """Calibrate against labelled grid positions, not font bounding boxes."""
    xs, ys = [], []
    for drawing in drawings:
        if len(drawing['items']) != 1:
            continue
        item = drawing['items'][0]
        if item[0] != 'l':
            continue
        a, b = item[1:]
        if abs(a.x - b.x) < .01 and abs(abs(a.y - b.y) - rect.height) < .1:
            xs.append(a.x)
        if abs(a.y - b.y) < .01 and abs(abs(a.x - b.x) - rect.width) < .1:
            ys.append(a.y)
    xp, yp = [], []
    for x0, y0, x1, y1, word, *_ in page.get_text('words'):
        try:
            value = float(word)
        except ValueError:
            continue
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        if rect.x0 - 1 <= x <= rect.x1 + 1 and rect.y1 < y0 < rect.y1 + 16:
            pos = min(xs, key=lambda v: abs(v - x))
            if abs(pos - x) < 2:
                xp.append((pos, value))
        if rect.x0 - 40 < x1 < rect.x0 - 1 and rect.y0 - 8 < y < rect.y1 + 8:
            pos = min(ys, key=lambda v: abs(v - y))
            if abs(pos - y) < 2:
                yp.append((pos, value))
    maps = []
    for pairs in (xp, yp):
        if len(pairs) < 2:
            raise ValueError('Insufficient labelled ticks for PDF calibration')
        pixels, values = np.asarray(pairs).T
        fit = np.polyfit(pixels, values, 1)
        if np.max(np.abs(np.polyval(fit, pixels) - values)) > .02:
            raise ValueError('Inconsistent PDF tick calibration')
        maps.append(fit)
    return maps


def _curve(drawings, color):
    candidates = [d for d in drawings if d['color'] is not None
                  and np.max(np.abs(np.array(d['color']) - _rgb(color))) < .002
                  and len(d['items']) > 3]
    if len(candidates) != 1:
        raise ValueError(f'Expected one data curve for {color}, got {len(candidates)}')
    items = candidates[0]['items']
    if any(item[0] != 'l' for item in items):
        raise ValueError('Expected a polyline in the source PDF')
    return np.array([tuple(items[0][1])] + [tuple(item[2]) for item in items])


def _source(path, root):
    return {'path': str(path.resolve().relative_to(root.resolve())),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def recover(cdf_pdf, queue_root):
    import fitz

    root = queue_root.parent
    references = {key: {'label': label, 'metrics': {}} for key, label in
                  [('astraea', 'Astraea'), ('cubic', 'CUBIC'), ('bbr3', 'BBR3')]}
    with fitz.open(cdf_pdf) as doc:
        page = doc[0]
        axes = _axes(page)
        if len(axes) != 3:
            raise ValueError('Expected three panels in the archived CDF')
        for metric, (rect, drawings) in zip(('goodput', 'srtt', 'avg_rtt'), axes):
            xmap, ymap = _axis_maps(page, rect, drawings)
            for key, color in COLORS.items():
                points = _curve(drawings, color)
                x, pct = np.polyval(xmap, points[:, 0]), np.polyval(ymap, points[:, 1])
                # Retain only the displayed source range; never extrapolate a tail.
                lo, hi = sorted(np.polyval(xmap, [rect.x0, rect.x1]))
                inside = (x >= lo) & (x <= hi)
                clipped_x = np.unique(np.r_[max(lo, x[0]), x[inside], min(hi, x[-1])])
                clipped_pct = np.interp(clipped_x, x, pct)
                if np.any(np.diff(x) < -1e-4) or np.any(np.diff(pct) < -.01):
                    raise ValueError('Recovered CDF is not monotonic')
                references[key]['metrics'][metric] = {
                    'x': clipped_x.tolist(), 'pct': np.clip(clipped_pct, 0, 100).tolist(),
                    'method': 'Vector CDF curve calibrated to labelled ticks; source range only',
                    'source': _source(cdf_pdf, root), 'trials': 50,
                }
    # Individual BBR3 PDFs contain goodput and scheduled RTT, not measured RTT.
    runs = []
    for pdf in sorted((queue_root / 'bbr3').glob('run*/run_plot.pdf'),
                      key=lambda p: int(p.parent.name[3:])):
        with fitz.open(pdf) as doc:
            axes = _axes(doc[0])
            if len(axes) != 2:
                raise ValueError(f'Expected two panels in {pdf}')
            rect, drawings = axes[1]
            xmap, ymap = _axis_maps(doc[0], rect, drawings)
            points = _curve(drawings, '#4878cf')
            t, rate = np.polyval(xmap, points[:, 0]), np.polyval(ymap, points[:, 1])
            if np.any(np.diff(t) <= 0) or len(t) < 10:
                raise ValueError(f'Invalid goodput trace in {pdf}')
            # Saved traces use one-second bins. Interpolate points removed by
            # PDF path simplification; average bin values without inventing
            # samples outside the retained trace.
            sample_times = np.arange(np.ceil(t[0] - .001), np.floor(t[-1] + .001) + 1)
            mean = float(np.mean(np.interp(sample_times, t, rate)))
            runs.append({'run': int(pdf.parent.name[3:]), 'mean_goodput_mbps': mean,
                         'samples': len(sample_times), 'source': _source(pdf, root)})
    if len(runs) != 50:
        raise ValueError(f'Expected 50 BBR3 run PDFs, got {len(runs)}')
    references['bbr3']['metrics']['goodput'] = {
        'x': sorted(run['mean_goodput_mbps'] for run in runs),
        'pct': (np.arange(1, len(runs) + 1) * 100 / len(runs)).tolist(),
        'method': 'Mean of 1-second goodput samples interpolated from simplified vector paths',
        'trials': len(runs), 'runs': runs,
    }
    references['bbr3']['unavailable'] = {
        'srtt': 'Run PDFs show scheduled RTT only, not measured RTT',
        'avg_rtt': 'Run PDFs show scheduled RTT only, not measured RTT',
    }
    return {'schema_version': 1, 'approximate': True, 'queue': queue_root.name,
            'references': references}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cdf-pdf', type=Path, required=True)
    parser.add_argument('--queue-root', type=Path, required=True)
    args = parser.parse_args()
    result = recover(args.cdf_pdf, args.queue_root)
    target = args.queue_root / 'pdf_reference_cdfs.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Recovered approximate references: {target}')


if __name__ == '__main__':
    main()
