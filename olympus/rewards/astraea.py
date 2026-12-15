"""Astraea reward plugin (EuroSys '24, Liao et al., section 3.3 "Reward block").

The paper's reward is GLOBAL — a linear combination over all active flows:

    R = c0*R_thr - c1*R_lat - c2*R_loss - c3*R_fair - c4*R_stab      (Eq. 8)

with (Eq. 4-6):
    R_thr  = sum_i(thr_i) / c                (link utilization)
    R_lat  = max(mean_i(lat_i) - (1+beta)*d0, 0) * p_rate
    R_loss = mean_i(loss_i / thr_i)
    R_fair = std_i(avg_thr_i) / sum_i(avg_thr_i)     (across flows)
    R_stab = mean_i(std_w(thr_i) / avg_thr_i)        (across w MTPs)

and is bounded to (-c0, c0). Only the learner sees all flows, so the true
team reward is assembled there (``algorithms/paper_models/ma_td3/model.astraea_team_reward``)
from the per-flow statistics each worker pushes. This worker-side plugin
provides:

  * the flow's OWN view of the non-relational terms (R_thr/R_lat/R_loss with
    n=1) — logged per step and useful as a local diagnostic;
  * ``flow_present`` scheduling so starved
    but scheduled flows keep pushing experiences (MARL mask semantics);
  * the per-step link context (``link_bw_bytes``, ``rtt_ref_us``) that the
    worker copies into each Experience for the learner's global reward and
    global critic state.

Weights default to the paper's tech-report Table 4 values: c0=0.1, c1=0.02,
c2=1.0, c3=0.02, c4=0.01, with the reward bounded to (-0.1, 0.1) as stated
in section 3.3. beta is not published; default 0.5. d0 is taken as the
flow's observed min_rtt (its propagation-delay baseline). Override any of
them in the config under ``algorithms.ma_td3.reward``.
"""

import os
import time

from olympus.common import link_context, runtime_config
from olympus.common.flow_schedule import FlowSchedule


MSS_BYTES = 1460.0

DEFAULT_WEIGHTS = {
    'throughput_weight': 0.1,   # c0
    'latency_weight': 0.02,     # c1
    'loss_weight': 1.0,         # c2
    'fairness_weight': 0.02,    # c3 (learner-side only)
    'stability_weight': 0.01,   # c4 (learner-side only)
    'delay_coefficient': 0.5,   # beta
    'reward_clip': 0.1,         # bound of Eq. 8
    # Upper bound on the raw R_lat term (before c1). R_lat = excess_delay_s *
    # pacing_rate_pkts_per_s, so on deep-buffer episodes (bdp_mult up to 16) a
    # few ms of bufferbloat with zero loss drives R_lat into the tens, and
    # c1*R_lat then dwarfs the 0.1 throughput ceiling — an ordinary CWND
    # overshoot gets stored as the maximum -reward_clip penalty, which pushes
    # TD3's pessimistic actor into the CWND-floor corner (the collapse seen in
    # astraea_20260715-* runs). Any R_lat above reward_clip/latency_weight
    # already saturates the clip, so bounding it there removes no gradient.
    # Default inf keeps the paper-faithful Eq. 5; astraea.yaml sets it to 5.0.
    'latency_cap': float('inf'),
}


def reward_weights(cfg: dict = None) -> dict:
    """Resolve the Astraea reward coefficients from the run config."""
    cfg = cfg if cfg is not None else runtime_config.load_config()
    out = dict(DEFAULT_WEIGHTS)
    for key in out:
        value = runtime_config.reward_value(cfg, key)
        if value is not None:
            out[key] = float(value)
    return out


def latency_threshold_us(min_rtt_us, delay_coefficient):
    """(1 + beta) * d0 in microseconds (scalar or numpy array).

    d0 is the flow's observed ``min_rtt`` — its propagation-delay baseline.
    R_lat is meant to stay zero until queueing inflates latency beyond the
    no-load baseline (times 1+beta); since our latency signal ``avg_urtt``
    is a round-trip time, the matching baseline is the round-trip min_rtt.
    Using anything below the no-load RTT as d0 puts the threshold under the
    zero-queue floor, turning R_lat into an always-on penalty proportional
    to pacing rate — under such a reward starvation is optimal (the failure
    mode of the astraea_20260714-023749 run).
    """
    return (1.0 + float(delay_coefficient)) * min_rtt_us


class RewardCalc:
    """Per-flow Astraea statistics for the centralized MA-TD3 learner."""

    def __init__(self, initial_bw_bytes_s=100e6 / 8, initial_rtt_us=20000.,
                 link_schedule=None, episode_start=0., interval_ms=20.,
                 flow_start_delays=None, flow_durations=None, agent_id=0,
                 weights=None):
        self._weights = dict(weights or reward_weights())
        self._schedule = FlowSchedule(episode_start, flow_start_delays,
                                      flow_durations, agent_id)
        self._bandwidth = link_context.build_step_trace(
            initial_bw_bytes_s, link_schedule, episode_start, 'bw',
            transform=lambda mbps: float(mbps) * 1e6 / 8)
        self._rtt = link_context.build_step_trace(
            initial_rtt_us, link_schedule, episode_start, 'delay',
            transform=lambda ms: float(ms) * 1000.)
        self.max_tput = 1.
        self.srtt_us = 0.
        self.last_components = {}

    def step(self, info):
        avg_thr = float(info.get('avg_thr', 0.0) or 0.0)
        avg_urtt = float(info.get('avg_urtt', 0.0) or 0.0)
        min_rtt = float(info.get('min_rtt', 0.0) or 0.0)
        loss_ratio = float(info.get('loss_ratio', 0.0) or 0.0)
        pacing_rate = float(info.get('pacing_rate', 0.0) or 0.0)

        self.max_tput = max(self.max_tput, avg_thr)
        self.srtt_us = float(info.get('srtt_us') or 0.) / 8. or avg_urtt
        now = (self._schedule.origin + float(info['time_s'])
               if info.get('time_s') is not None else time.monotonic())
        link_bw = max(self._bandwidth.at(now), 1.)
        rtt_ref = max(self._rtt.at(now), 1.)
        flow_present, active_flows = self._schedule.membership(info)

        w = self._weights
        r_thr = avg_thr / link_bw
        # d0 = the flow's own min_rtt; no latency signal yet -> no penalty.
        if avg_urtt > 0.0 and min_rtt > 0.0:
            threshold_us = latency_threshold_us(
                min_rtt, w['delay_coefficient'])
            lat_excess_s = max(avg_urtt - threshold_us, 0.0) / 1e6
        else:
            lat_excess_s = 0.0
        r_lat = min(lat_excess_s * (pacing_rate / MSS_BYTES), w['latency_cap'])
        r_loss = loss_ratio / avg_thr if avg_thr > 0.0 else 0.0

        unclipped = (
            w['throughput_weight'] * r_thr
            - w['latency_weight'] * r_lat
            - w['loss_weight'] * r_loss
        )
        clip = w['reward_clip']
        reward = float(min(max(unclipped, -clip), clip))

        self.last_components = {
            'base': reward,
            'unclipped': unclipped,
            'r_thr': r_thr,
            'r_lat': r_lat,
            'r_loss': r_loss,
            'link_bw_bytes': link_bw,
            'link_bw_mbps': link_bw * 8.0 / 1e6,
            'rtt_ref_us': rtt_ref,
            'active_flows': float(active_flows),
            'flow_present': float(flow_present),
        }
        return reward


def make_reward_calc():
    bw, rtt, events = link_context.context_values()
    start = float(os.environ.get('OC_EPISODE_START', '0')) or time.monotonic()
    calc = RewardCalc(bw * 1e6 / 8., rtt, events, start)
    calc._schedule = FlowSchedule.from_env(start)
    return calc


__all__ = [
    'DEFAULT_WEIGHTS',
    'MSS_BYTES',
    'RewardCalc',
    'latency_threshold_us',
    'make_reward_calc',
    'reward_weights',
]
