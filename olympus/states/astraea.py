"""Astraea/DeepCC TCP observation state.

This is the exact 10-feature transform used by ``astraea.agent.definitions``
for per-flow state. It expects real DeepCC/TCP_INFO-style fields, not
CleanSlate's seven normalized observations. The transform itself lives in
``common/astraea_observation.py``; this plugin feeds it the kernel ``min_rtt``
and the measured peak throughput.
"""

from olympus.common.astraea_observation import (  # noqa: F401
    STATE_DIM,
    STATE_FEATURES,
    STATE_HIGH,
    STATE_LOW,
    astraea_observation,
    finite_float as _finite_float,
    loss_ratio as _loss_ratio,
    require_raw_fields,
)


STATE_FEATURE_VERSION = 'astraea_deepcc_observation_v1'


def __getattr__(name):
    """Build the torch mirrors of the bounds on first access (PEP 562).

    ``normalize_state`` is pure numpy; only the learners read
    ``STATE_LOW_T`` / ``STATE_HIGH_T``, and they own torch already. Importing
    torch at module scope instead charged every deployment worker ~215 MB of
    resident memory for two small tensors it never touches -- the dominant
    per-flow cost of the inference service at scale (see
    the former service-overhead benchmark).
    """
    if name in ('STATE_LOW_T', 'STATE_HIGH_T'):
        import torch
        value = torch.from_numpy(
            STATE_LOW if name == 'STATE_LOW_T' else STATE_HIGH)
        globals()[name] = value
        return value
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def _require_deepcc_fields(info: dict) -> None:
    require_raw_fields(info, 'astraea_deepcc')


def normalize_state(info: dict):
    _require_deepcc_fields(info)
    max_tput = max(
        _finite_float(info, 'max_tput'),
        _finite_float(info, 'peak_thr'),
        _finite_float(info, 'avg_thr'),
        0.0,
    )
    return astraea_observation(info, _finite_float(info, 'min_rtt'), max_tput)
