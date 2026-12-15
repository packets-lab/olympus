"""Where each ``benchmarks`` suite keeps its results.

Read a suite's results folder from its config rather than spelling it out:
the stochastic results are not always in ``<suite>/data_stochastic``. The
two-flow intra- and inter-RTT results, for example, are in
``intra/two_flow`` and ``inter/two_flow``.
"""

from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent


def config_path(suite: str, stochastic: bool = True) -> Path:
    """The suite's config_stochastic.yaml, or config.yaml for deterministic."""
    name = 'config_stochastic.yaml' if stochastic else 'config.yaml'
    return HERE.parent / 'olympus' / 'configs' / 'benchmarks' / suite / name


def output_root(suite: str, stochastic: bool = True) -> Path:
    """The suite's ``output_root``, resolved against its own folder.

    ``suite`` is the folder below ``benchmarks``, such as ``inter``,
    ``intra`` or ``intra/three_flow``.
    """
    config = config_path(suite, stochastic)
    with config.open() as handle:
        root = Path(str((yaml.safe_load(handle) or {}).get('output_root', 'data')))
    return root if root.is_absolute() else (config.parent / root).resolve()
