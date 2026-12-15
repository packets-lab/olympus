"""Membership of flows in a scheduled network episode."""

import json
import os
import time


class FlowSchedule:
    def __init__(self, episode_start, starts=None, durations=None, agent_id=0):
        self.origin = episode_start
        self.agent_id = int(agent_id)
        self.windows = []
        durations = durations or []
        for i, delay in enumerate(starts or [0]):
            start = max(0., float(delay))
            duration = durations[i] if i < len(durations) else None
            stop = (float("inf") if duration in (None, "")
                    else start + max(0., float(duration)))
            self.windows.append((start, stop))

    @classmethod
    def from_env(cls, episode_start):
        return cls(episode_start,
                   json.loads(os.environ.get("OC_FAIR_FLOW_START_DELAYS") or "[]"),
                   json.loads(os.environ.get("OC_FAIR_FLOW_DURATIONS") or "[]"),
                   os.environ.get("SAO_AGENT_ID") or 0)

    def membership(self, info):
        elapsed = info.get("time_s")
        if elapsed is None:
            elapsed = time.monotonic() - self.origin
        elapsed = max(0., float(elapsed))
        present = [start <= elapsed + 1e-6 and elapsed <= stop
                   for start, stop in self.windows]
        index = self.agent_id
        return (present[index] if 0 <= index < len(present) else False,
                sum(present))
