"""Names of immutable checkpoint copies next to a rolling checkpoint.

Shared by learners that write step snapshots and by the orchestrator, which
benchmarks them. Episode copies are ``<alg>_<episodes>_cwnd_model.pt``; step
snapshots are ``<alg>_step<updates>_cwnd_model.pt`` so the two never collide
and episode-number parsers (``_(\\d+)_cwnd_model.pt``) ignore step files.
"""

import os

_MARKER = '_cwnd_model'


def step_snapshot_path(checkpoint_path: str, step: int) -> str:
    directory, name = os.path.split(os.path.abspath(checkpoint_path))
    stem, ext = os.path.splitext(name)
    ext = ext or '.pt'
    if stem.endswith(_MARKER):
        return os.path.join(
            directory, f'{stem[:-len(_MARKER)]}_step{int(step)}{_MARKER}{ext}')
    return os.path.join(directory, f'{stem}_step{int(step)}{ext}')
