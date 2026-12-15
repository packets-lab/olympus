"""Adapt an astraea_listener socket process to the Olympus SAC worker."""

import os
import re
import sys
import time


_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _safe_id(value) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value or 'unknown'))


def prepare_worker_environment() -> None:
    """Translate generic deployment-listener variables to SAC conventions."""
    aliases = {
        'OC_FLOW_FD': 'ASTRAEA_FLOW_FD',
        'OC_FLOW_ID': 'ASTRAEA_FLOW_ID',
        'SAO_CONFIG': 'ASTRAEA_CONFIG',
        'SAO_CHECKPOINT': 'ASTRAEA_MODEL',
    }
    for target, source in aliases.items():
        if not os.environ.get(target) and os.environ.get(source):
            os.environ[target] = os.environ[source]

    flow_id = os.environ.get('OC_FLOW_ID', '0')
    os.environ.setdefault('OC_CPORT', flow_id)
    os.environ.setdefault('OC_STATE_FD', '-1')
    os.environ.setdefault('SAO_REQUIRE_CHECKPOINT', '1')
    os.environ.setdefault('SAO_EPISODE', os.environ.get(
        'OLYMPUS_CRL_EPOCH', str(int(time.time()))))

    trace_dir = os.environ.get('OLYMPUS_TRACE_DIR', '')
    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)
        os.environ['SAO_TRACE_LOG'] = os.path.join(
            trace_dir, f'sac_crl{_round_tag()}_flow_{_safe_id(flow_id)}'
                       f'_pid_{os.getpid()}.csv')


def _round_tag() -> str:
    """``_round0007`` when a benchmark round marker is present, else ''.

    The scanner spawns a worker whenever a flow appears, so a worker cannot be
    told its round at launch.  The benchmark instead rewrites a marker file
    before each round and the worker reads it as it attaches, which is what
    lets traces be grouped into the rounds that become plotted points.  A
    plain service deployment has no marker and keeps the original naming.
    """
    path = os.environ.get('OLYMPUS_ROUND_FILE', '')
    if not path:
        return ''
    try:
        with open(path) as handle:
            return f'_round{int(handle.read().strip()):04d}'
    except (OSError, ValueError):
        return ''


def main() -> None:
    prepare_worker_environment()
    from olympus.algorithms.paper_models.sac.worker import run
    run()


if __name__ == '__main__':
    main()
