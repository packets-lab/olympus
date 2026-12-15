#!/usr/bin/env python3
"""Plot the inter_five_flow_inverse suite: see benchmarks.staggered_plot."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import staggered_plot


SUITE = 'inter_five_flow_inverse'


def plot_from_config(config_path: str) -> int:
    return staggered_plot.plot_from_config(config_path, SUITE)


def main(argv=None) -> int:
    return staggered_plot.main(SUITE, Path(__file__).parent, argv)


if __name__ == '__main__':
    raise SystemExit(main())
