"""Ten per-flow Dreamer features. This module never reads ``min_rtt`` and does not
create or update a Kalman estimator.
"""

import math

import numpy as np


STATE_FEATURE_VERSION = 'dreamer_observation_v1'
STATE_FEATURES = [
    'delta_cwnd',
    'avg_urtt',
    'cwnd_log',
    'thr_over_peak',
    'pacing_over_peak',
    'inflight_over_cwnd',
    'delta_rtt',
    'retrans_ratio',
    'avg_thr',
    'srtt',
]

STATE_LOW = np.array(
    [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)
STATE_HIGH = np.array(
    [1.0, 8.0, 8.0, 2.0, 2.0, 4.0, 1.0, 1.0, 5.0, 5.0],
    dtype=np.float32,
)
STATE_DIM = len(STATE_FEATURES)


def __getattr__(name):
    """Build the torch mirrors of the bounds on first access (PEP 562).

    ``normalize_state`` is pure numpy; only mbpo_td3's model and learner read
    ``STATE_LOW_T`` / ``STATE_HIGH_T``, and both already own torch. Importing
    torch at module scope instead charged every deployment worker ~215 MB of
    resident memory for two ten-element tensors it never touches, which is the
    dominant per-flow cost of the inference service at scale (see
    the former service-overhead benchmark). Attribute access keeps the public
    API identical for the algorithms that do want the tensors.
    """
    if name in ('STATE_LOW_T', 'STATE_HIGH_T'):
        import torch
        value = torch.from_numpy(
            STATE_LOW if name == 'STATE_LOW_T' else STATE_HIGH)
        globals()[name] = value
        return value
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def normalize_state(info: dict) -> np.ndarray:
    """Normalize observable TCP measurements into the Dreamer state vector."""
    cwnd = max(int(info.get('cwnd', 1) or 1), 1)
    avg_thr = float(info.get('avg_thr', 0.0) or 0.0)
    avg_urtt = float(info.get('avg_urtt', 0.0) or 0.0)
    srtt_raw = float(info.get('srtt_us', 0.0) or 0.0)
    srtt_us = (srtt_raw / 8.0) if srtt_raw > 0 else avg_urtt
    srtt_us = max(srtt_us, 1.0)
    pacing_rate = float(info.get('pacing_rate', 0.0) or 0.0)
    packets_out = float(info.get('packets_out', 0.0) or 0.0)
    retrans_out = float(info.get('retrans_out', 0.0) or 0.0)
    prev_urtt = float(info.get('prev_urtt', 0.0) or 0.0)
    prev_cwnd = float(info.get('prev_cwnd', cwnd) or cwnd)
    peak_thr = float(info.get('peak_thr', 0.0) or 0.0)

    bw_ref = max(peak_thr, pacing_rate, 1.0)
    delta_rtt = float(np.clip(
        (avg_urtt - prev_urtt) / max(prev_urtt, 1.0), -1.0, 1.0))
    delta_cwnd = float(np.clip(
        (cwnd - prev_cwnd) / max(prev_cwnd, 1.0), -1.0, 1.0))
    cwnd_log = math.log1p(float(cwnd)) / math.log1p(10_000.0)

    state = np.array([
        delta_cwnd,
        avg_urtt / 1e5,
        cwnd_log,
        max(avg_thr / bw_ref, 0.0),
        max(pacing_rate / bw_ref, 0.0),
        max(packets_out / max(cwnd, 1), 0.0),
        delta_rtt,
        min(retrans_out / max(packets_out, 1.0), 1.0),
        avg_thr / 1e7,
        srtt_us / 1e5,
    ], dtype=np.float32)
    state = np.nan_to_num(
        state, nan=0.0, posinf=STATE_HIGH, neginf=STATE_LOW)
    return np.clip(state, STATE_LOW, STATE_HIGH)
