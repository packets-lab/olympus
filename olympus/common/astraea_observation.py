"""The Astraea/DeepCC 10-feature per-flow observation transform.

This is the transform of ``astraea.agent.definitions.transform_state`` (the
released inference bundle). The two references it normalises by are explicit
arguments so state plugins can choose where they come from:

* ``states.astraea`` passes the kernel ``min_rtt`` and the measured
  peak throughput (the released agent's inputs);
Rates are bytes/s and RTTs are microseconds, as in TCP_INFO.
"""

import numpy as np


STATE_FEATURES = [
    'avg_thr_over_max_tput',
    'avg_urtt_over_min_rtt',
    'srtt_over_min_rtt',
    'cwnd_bdp_ratio',
    'max_tput_scaled',
    'min_rtt_scaled',
    'loss_ratio_over_max_tput',
    'packets_out_over_cwnd',
    'pacing_over_max_tput',
    'retrans_out_over_cwnd',
]
STATE_DIM = len(STATE_FEATURES)
STATE_LOW = np.zeros(STATE_DIM, dtype=np.float32)
STATE_HIGH = np.array(
    [10.0, 2.0, 2.0, 2.0, 1000.0, 1000.0, 10.0, 1000.0, 2.0, 1000.0],
    dtype=np.float32,
)

REQUIRED_RAW_FIELDS = (
    'avg_thr',
    'avg_urtt',
    'min_rtt',
    'srtt_us',
    'cwnd',
    'pacing_rate',
    'packets_out',
    'retrans_out',
)


def require_raw_fields(info: dict, state_name: str) -> None:
    missing = [key for key in REQUIRED_RAW_FIELDS if key not in info]
    if missing:
        raise ValueError(
            f'{state_name} state requires raw DeepCC/Astraea fields; missing '
            + ', '.join(missing)
            + '. CleanSlate normalized observations cannot be converted into '
            'the Astraea state space without changing the RayNet runner to '
            'emit these fields.')


def finite_float(info: dict, key: str, default=0.0) -> float:
    try:
        value = float(info.get(key, default) or 0.0)
    except (TypeError, ValueError):
        return float(default)
    return value if np.isfinite(value) else float(default)


def loss_ratio(info: dict) -> float:
    """Lost bytes per second (the backend's ``loss_ratio`` is already a rate)."""
    for key in ('loss_ratio', 'loss_rate'):
        if key in info:
            return max(finite_float(info, key), 0.0)

    loss_bytes = None
    for key in ('loss_bytes', 'lost_bytes'):
        if key in info:
            loss_bytes = max(finite_float(info, key), 0.0)
            break
    if loss_bytes is None:
        return 0.0

    interval_s = finite_float(info, 'interval_s')
    if interval_s <= 0.0:
        interval_s = finite_float(info, 'delta_t')
    if interval_s <= 0.0:
        interval_s = finite_float(info, 'interval_ms') / 1000.0
    return loss_bytes / max(interval_s, 1e-9)


def astraea_observation(info: dict, min_rtt: float, max_tput: float) -> np.ndarray:
    """Astraea features with ``min_rtt`` (us) and ``max_tput`` (bytes/s) given."""
    avg_thr = finite_float(info, 'avg_thr')
    avg_urtt = finite_float(info, 'avg_urtt')
    srtt_us = finite_float(info, 'srtt_us')
    cwnd = max(finite_float(info, 'cwnd'), 1.0)
    pacing_rate = finite_float(info, 'pacing_rate')
    packets_out = finite_float(info, 'packets_out')
    retrans_out = finite_float(info, 'retrans_out')
    loss = loss_ratio(info)

    if avg_thr == 0.0:
        thr_feature = 0.5
    else:
        thr_feature = avg_thr / max_tput if max_tput > 0.0 else 0.0

    if avg_urtt == 0.0:
        urtt_feature = 2.0
    elif min_rtt == 0.0:
        urtt_feature = 0.0
    else:
        urtt_feature = avg_urtt / min_rtt

    if srtt_us == 0.0:
        srtt_feature = 2.0
    elif min_rtt == 0.0:
        srtt_feature = 0.0
    else:
        srtt_feature = srtt_us / 8.0 / min_rtt

    if min_rtt == 0.0 or max_tput == 0.0:
        cwnd_feature = 0.0
    else:
        cwnd_feature = (
            cwnd * 1460.0 * 8.0 / (min_rtt / 1e6) / max_tput / 10.0
        )

    s = np.array([
        thr_feature,
        urtt_feature,
        srtt_feature,
        cwnd_feature,
        max_tput / 1e7,
        min_rtt / 5e5,
        loss / max_tput if max_tput > 0.0 else 0.0,
        packets_out / cwnd,
        pacing_rate / max_tput if max_tput > 0.0 else 0.0,
        retrans_out / cwnd,
    ], dtype=np.float32)

    s = np.nan_to_num(s, nan=0.0, posinf=STATE_HIGH, neginf=STATE_LOW)
    for index in (1, 2, 3, 8):
        if s[index] > 2.0:
            s[index] = 2.0
    return s
