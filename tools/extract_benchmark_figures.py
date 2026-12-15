#!/usr/bin/env python3
"""Recover approximate plotted benchmark aggregates from the archived PDFs.

Values come from PDF vector coordinates. They are not raw measurements.
"""
import argparse
import csv
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / 'data_published/source_figures/benchmarks_paper'
OUTPUT = ROOT / 'data_published/benchmarks/recovered'
COLORS = (
    (0.047, 0.365, 0.647), (0.000, 0.725, 0.271),
    (1.000, 0.584, 0.000), (0.518, 0.357, 0.592),
    (1.000, 0.173, 0.000), (0.588, 0.294, 0.000),
)
LABELS = {
    'paper_figure.pdf': ('astraea-paper', 'astraea-olympus', 'orca-paper',
                         'orca-olympus', 'dreamer'),
    'paper_figure_sim.pdf': ('astraea-paper', 'astraea-olympus',
                             'astraea-olympus-sim', 'orca-paper',
                             'orca-olympus', 'dreamer'),
}


def color_key(path):
    color = path.get('color')
    return tuple(round(v, 3) for v in color) if color else None


def recover(pdf_path):
    """Return fairness and efficiency values approximated from one PDF page."""
    doc = fitz.open(pdf_path)
    try:
        page = doc[0]
        drawings = page.get_drawings()
        spines = sorted(
            (d['rect'] for d in drawings
             if d['type'] == 's' and color_key(d) == (0.0, 0.0, 0.0)
             and d['rect'].width < 0.01 and d['rect'].height > 50),
            key=lambda r: r.x0)
        if len(spines) != 6:
            raise ValueError(f'{pdf_path}: expected six panel spines')
        ytop, ybottom = spines[0].y0, spines[0].y1
        labels = LABELS[pdf_path.name]
        fairness, efficiency = [], []
        for color, label in zip(COLORS, labels):
            series = []
            for d in drawings:
                r, items = d['rect'], d['items']
                if (d['type'] == 's' and color_key(d) == color
                        and d['stroke_opacity'] > 0.99 and len(items) == 9
                        and all(item[0] == 'l' for item in items)
                        and r.x0 > spines[0].x0 and r.x1 < spines[3].x0
                        and r.y0 > ytop - 0.1 and r.y1 < ybottom + 0.1):
                    series.append(d)
            series.sort(key=lambda d: d['rect'].x0)
            if len(series) != 2:
                raise ValueError(f'{pdf_path}: expected two fairness series for {label}')
            for panel, d in zip(('intra_rtt', 'inter_rtt'), series):
                items = d['items']
                points = [items[0][1]] + [item[2] for item in items]
                for idx, point in enumerate(points):
                    bars = [x for x in drawings
                            if x['type'] == 's' and color_key(x) == color
                            and abs(x['stroke_opacity'] - 0.5) < 0.01
                            and len(x['items']) == 1 and x['items'][0][0] == 'l'
                            and x['rect'].width < 0.01
                            and abs(x['rect'].x0 - point.x) < 0.005]
                    if len(bars) != 1:
                        raise ValueError(f'{pdf_path}: missing error bar for {label}, {panel}, point {idx}')
                    mean = -0.1 + (ybottom - point.y) * 1.2 / (ybottom - ytop)
                    std = bars[0]['rect'].height * 0.6 / (ybottom - ytop)
                    fairness.append((panel, label, 20 * (idx + 1),
                                     round(mean, 6), round(std, 6)))
            markers = [d for d in drawings
                       if d['type'] == 's' and color_key(d) == color
                       and d['stroke_opacity'] > 0.99
                       and d['rect'].x0 > spines[4].x0
                       and d['rect'].x1 < spines[5].x0
                       and d['rect'].y0 > ytop and d['rect'].y1 < ybottom
                       and 3.9 < d['rect'].width < 4.1
                       and 3.9 < d['rect'].height < 4.1]
            if len(markers) != 2:
                raise ValueError(f'{pdf_path}: expected two efficiency markers for {label}')
            # Match the labeled x ticks to the corresponding vector tick marks.
            ticks = [d['rect'].x0 for d in drawings
                     if color_key(d) == (0.0, 0.0, 0.0)
                     and d['rect'].width < 0.01 and 2.9 < d['rect'].height < 3.1
                     and abs(d['rect'].y1 - ybottom) < 0.01
                     and d['rect'].x0 > spines[4].x0]
            positions = {}
            for w in page.get_text('words'):
                if w[4] in ('1.25', '1.50') and w[1] > ybottom and w[0] > spines[4].x0:
                    x = (w[0] + w[2]) / 2
                    positions[float(w[4])] = min(ticks, key=lambda t: abs(t - x))
            if set(positions) != {1.25, 1.5}:
                raise ValueError(f'{pdf_path}: efficiency x-axis ticks missing')
            for d in markers:
                r = d['rect']; x = (r.x0 + r.x1) / 2; y = (r.y0 + r.y1) / 2
                marker = d['items'][0][0]
                if marker not in ('l', 're'):
                    raise ValueError(f'{pdf_path}: unrecognized RTT marker')
                rtt = 10 if marker == 'l' else 100
                delay = 1.5 + (x - positions[1.5]) * (1.25 - 1.5) / (positions[1.25] - positions[1.5])
                throughput = 1.05 - (y - ytop) * 0.65 / (ybottom - ytop)
                efficiency.append((label, rtt, round(delay, 6), round(throughput, 6)))
        return fairness, efficiency
    finally:
        doc.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename in LABELS:
        fairness, efficiency = recover(FIGURES / filename)
        stem = Path(filename).stem
        for suffix, columns, rows in (
            ('fairness', ('panel', 'approach', 'rtt_ms', 'goodput_ratio_mean_approx', 'goodput_ratio_std_approx'), fairness),
            ('efficiency', ('approach', 'rtt_ms', 'normalized_delay_mean_approx', 'normalized_throughput_mean_approx'), efficiency),
        ):
            with (args.output_dir / f'{stem}_{suffix}_approx.csv').open('w', newline='') as f:
                writer = csv.writer(f); writer.writerow(columns); writer.writerows(rows)
            print(f'{stem} {suffix}: {len(rows)} approximated plot points')


if __name__ == '__main__':
    main()
