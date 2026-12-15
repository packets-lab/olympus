"""Tests for the held-out world-model forecast evaluation.

They pin what the measure relies on: the CSV -> replay rebuild matches the
worker's push rule (including BBR-probe ticks), windows never span a
membership change, an oracle world model scores skill 1 and a model that
ignores its actions scores none, and held-out episodes really began after
the checkpoint was written.
"""

import os
import pathlib
import tempfile
import time
import unittest

import numpy as np
import torch
import yaml

from olympus.common.bbr_probe import BbrProbe
from olympus.world_model_eval import episodes as E
from olympus.world_model_eval import forecast as F
from olympus.world_model_eval import runs as R
from olympus.world_model_eval.models import symlog


def _write_csv(path, rows, header):
    with open(path, 'w') as handle:
        handle.write(','.join(header) + '\n')
        for row in rows:
            handle.write(','.join(str(v) for v in row) + '\n')


class ProbeReplayTest(unittest.TestCase):
    def test_matches_bbr_probe(self):
        probe = BbrProbe(enabled=True, probe_interval_s=1.0, probe_duration_s=0.1)
        rng = np.random.default_rng(0)
        t = np.cumsum(rng.uniform(0.02, 0.04, 400))
        active = rng.random(400) > 0.05
        expected = np.zeros(400, bool)
        for i in np.flatnonzero(active):
            _, locked, _ = probe.decide(float(t[i]), 100, 100)
            expected[i] = locked
        got = E.probe_locked(t, active, {'interval_s': 1.0, 'duration_s': 0.1})
        np.testing.assert_array_equal(got, expected)
        self.assertGreater(expected.sum(), 20)

    def test_disabled(self):
        self.assertFalse(E.probe_locked(np.arange(5.0), np.ones(5, bool), {}).any())


class LoadEpisodeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_replay_convention(self):
        header = ['t_s', 'group_step', 'cwnd_mult', 's0', 's1']
        # agent 0: inactive at g=3, duplicate g=5 (later row wins)
        a0 = [(0.0, 0, 1.0, 0.0, 0.0), (0.1, 1, 2.0, 1.0, 1.0), (0.2, 2, 0.5, 2.0, 2.0),
              (0.3, 3, 0.0, 3.0, 3.0), (0.4, 4, 1.0, 4.0, 4.0), (0.5, 5, 2.0, 5.0, 5.0),
              (0.51, 5, 1.0, 5.5, 5.5), (0.6, 6, 1.0, 6.0, 6.0)]
        a1 = [(0.0, 2, 1.0, 10.0, 10.0), (0.1, 3, 2.0, 11.0, 11.0)]
        _write_csv(self.dir / 'a0.csv', a0, header)
        _write_csv(self.dir / 'a1.csv', a1, header)
        team = [(0.0, 2, 0, 1, 7.0, 0.0), (0.0, 2, 1, 1, 9.0, 0.0),
                (0.0, 3, 0, 0, 4.0, 0.0)]
        _write_csv(self.dir / 'rc.csv', team,
                   ['t_s', 'group_step', 'agent_id', 'joint_complete', 'final_reward', 'x'])
        ep = E.load_episode({0: str(self.dir / 'a0.csv'), 1: str(self.dir / 'a1.csv')},
                            str(self.dir / 'rc.csv'), 2, 4, np.log2)
        M, A, S, G = ep['M'], ep['A'], ep['S'], ep['G']
        self.assertEqual(M.shape, (7, 4))
        # pushed iff active now and at the previous row
        np.testing.assert_array_equal(M[:, 0], [0, 1, 1, 0, 0, 1, 1])
        np.testing.assert_array_equal(M[:, 1], [0, 0, 0, 1, 0, 0, 0])
        self.assertFalse(M[:, 2:].any())
        # a_{t-1}: action of the previous row
        self.assertAlmostEqual(A[1, 0], 0.0)      # log2(1.0) from g=0
        self.assertAlmostEqual(A[2, 0], 1.0)      # log2(2.0) from g=1
        self.assertAlmostEqual(A[3, 1], 0.0)
        # duplicate group_step: the later push (row 0.51, previous row action log2(2))
        self.assertAlmostEqual(S[5, 0, 0], 5.5)
        self.assertAlmostEqual(A[5, 0], 1.0)
        self.assertAlmostEqual(A[6, 0], 0.0)      # previous row is the duplicate (mult 1.0)
        # team reward: mean over joint-complete rows only
        self.assertAlmostEqual(G[2], 8.0)
        self.assertTrue(np.isnan(G[3]) and np.isnan(G[0]))

    def test_probe_tick_drops_next_push(self):
        header = ['t_s', 'group_step', 'cwnd_mult', 's0']
        rows = [(0.03 * i, i, 1.0, float(i)) for i in range(60)]
        _write_csv(self.dir / 'a0.csv', rows, header)
        probe = {'interval_s': 1.0, 'duration_s': 0.1}
        ep = E.load_episode({0: str(self.dir / 'a0.csv')}, None, 1, 1, np.log2, probe)
        locked = E.probe_locked(np.array([r[0] for r in rows]), np.ones(60, bool), probe)
        expect = np.zeros(60, bool)
        expect[1:] = ~locked[:-1]
        np.testing.assert_array_equal(ep['M'][:, 0], expect)


class WindowTest(unittest.TestCase):
    def test_window_starts_respect_membership(self):
        present = np.zeros((40, 2), bool)
        present[2:30, 0] = True
        present[10:40, 1] = True
        starts = E.window_starts(present, horizon=5, min_context=3)
        for t0 in starts:
            seg = present[t0 - 3:t0 + 5]
            self.assertTrue((seg == seg[0]).all() and seg[0].any())
        # every valid origin is found
        brute = [t for t in range(3, 36)
                 if (present[t - 3:t + 5] == present[t - 3]).all() and present[t - 3].any()]
        self.assertEqual(sorted(starts.tolist()), brute)

    def test_sample_windows_pads_and_marks_start(self):
        ep = dict(S=np.arange(30 * 2 * 3, dtype=np.float32).reshape(30, 2, 3),
                  A=np.ones((30, 2), np.float32), M=np.zeros((30, 2), bool),
                  G=np.full(30, np.nan, np.float32))
        ep['M'][1:, 0] = True
        w = E.sample_windows([ep], 100, context=8, horizon=4, min_context=2, seed=0)
        self.assertEqual(w['x'].shape[1:], (12, 2, 3))
        for i, t0 in enumerate(w['t0']):
            np.testing.assert_array_equal(w['x'][i, 7], ep['S'][t0 - 1])
            np.testing.assert_array_equal(w['x'][i, 8 + 3], ep['S'][t0 + 3])
            lo = t0 - 8
            expect_start = max(0, 1 - lo)       # first tick with a flow, in window coords
            self.assertEqual(w['start'][i], expect_start)
        np.testing.assert_array_equal(w['members'], np.tile([True, False], (len(w['t0']), 1)))


class StratifiedWindowTest(unittest.TestCase):
    def test_equal_windows_per_flow_count(self):
        present = np.zeros((400, 3), bool)
        present[:, 0] = True                 # 1 flow everywhere ...
        present[100:300, 1] = True           # ... 2 flows in the middle
        present[150:200, 2] = True           # ... and a short 3-flow stretch
        ep = dict(S=np.zeros((400, 3, 2), np.float32), A=np.zeros((400, 3), np.float32),
                  M=present, G=np.full(400, np.nan, np.float32))
        w = E.sample_windows([ep], 0, context=8, horizon=4, min_context=4, seed=0,
                             per_flows=20)
        flows = w['members'].sum(-1)
        counts = {k: int((flows == k).sum()) for k in (1, 2, 3)}
        self.assertEqual(counts, {1: 20, 2: 20, 3: 20})
        self.assertEqual(w['candidates_by_flows']['3'], 50 - 4 - 4 + 1)


# ── scoring with toy models ──────────────────────────────────────────────────

class _Joint:
    """State is the last observation; ``follows`` adds the incoming action."""

    def __init__(self, follows):
        self.follows = follows

    def filter(self, x, a, m, g, start, context):
        return (x[:, context - 1],)

    @staticmethod
    def repeat(state, k):
        return (state[0].repeat(k, 1, 1),)

    def step(self, state, action, members):
        return (state[0] + action[..., None] * self.follows,)

    @staticmethod
    def decode(state):
        return symlog(state[0])

    @staticmethod
    def reward(state, members):
        return None


class _Local:
    def __init__(self, follows):
        self.follows = follows

    def filter(self, x, a, present, start, context):
        return (x[:, context - 1],)

    @staticmethod
    def repeat(state, k):
        return (state[0].repeat(k, 1),)

    def step(self, state, action):
        return (state[0] + action * self.follows,)

    @staticmethod
    def decode(state):
        return symlog(state[0])


def _toy_windows():
    """Observations integrate the previous action: s_t = s_{t-1} + a_{t-1}."""
    rng = np.random.default_rng(1)
    eps = []
    for _ in range(3):
        a = rng.normal(0, 1, (120, 2)).astype(np.float32)
        s = np.cumsum(a, 0)[..., None].repeat(2, -1).astype(np.float32) + 50.0
        eps.append(dict(S=s, A=a, M=np.ones((120, 2), bool), G=np.full(120, np.nan, np.float32)))
    return E.sample_windows(eps, 200, context=16, horizon=8, min_context=8, seed=0)


class ScoringTest(unittest.TestCase):
    def summary(self, follows):
        w = _toy_windows()
        errors = F.score(_Joint(follows), _Local(follows), w, 16, 8, 2, 8, 64, seed=0)
        return F.summarize(*errors, 2, 50, 0)

    def test_oracle_is_perfect_and_uses_actions(self):
        out = self.summary(1.0)
        for kind in ('joint', 'local'):
            self.assertAlmostEqual(out[kind]['skill_mean'], 1.0, places=5)
            self.assertAlmostEqual(out[kind]['filter_rmse'], 0.0, places=6)
        self.assertGreater(out['joint']['action_gain'], 0.5)
        self.assertIsNone(out['reward'])

    def test_groups_are_scored_separately(self):
        w = _toy_windows()
        errors = F.score(_Joint(1.0), _Local(1.0), w, 16, 8, 2, 8, 64, seed=0)
        groups = np.arange(len(w['t0'])) % 2
        out = F.summarize_groups(*errors, groups, 2, 20, 0)
        self.assertEqual(sorted(out), ['0', '1'])
        self.assertEqual(out['0']['windows'] + out['1']['windows'], len(w['t0']))
        for part in out.values():
            self.assertAlmostEqual(part['joint']['skill_mean'], 1.0, places=5)
            self.assertEqual(part['joint']['feature_skill'], {})

    def test_action_blind_model_has_no_skill_or_gain(self):
        out = self.summary(0.0)
        skill = np.array(out['joint']['skill'])
        self.assertTrue((skill <= 1e-6).all())
        # it *is* persistence, so where persistence is the better baseline skill is 0
        rmse_p = np.array(out['joint']['rmse_persistence'])
        rmse_t = np.array(out['joint']['rmse_trailing'])
        np.testing.assert_allclose(skill[rmse_p <= rmse_t], 0.0, atol=1e-6)
        self.assertAlmostEqual(out['joint']['action_gain'], 0.0, places=6)
        np.testing.assert_allclose(out['joint']['u_persistence'], 1.0, atol=1e-6)


# ── held-out selection ───────────────────────────────────────────────────────

class HeldOutTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp.name) / 'ma_dreamer_20990101-000000'
        (root / 'episodes').mkdir(parents=True)
        (root / 'checkpoints').mkdir()
        (root / 'telemetry').mkdir()
        cfg = {'runtime': {'algorithm': 'ma_dreamer', 'implementation': 'ma_dreamer',
                           'state': 'astraea', 'action': 'cwnd_multiplier'},
               'n_parallel': 2}
        with open(root / 'telemetry' / 'config.resolved.yaml', 'w') as handle:
            yaml.safe_dump(cfg, handle)
        self.root = root
        now = time.time() - 10_000
        self.ckpt_time = now + 1000
        # episode e runs [now + 100 e, now + 100 e + 60]
        for e in range(20):
            path = root / 'episodes' / f'ma_dreamer_state_ep{e:06d}_a0.csv'
            _write_csv(path, [(0.0, 0, 1.0, 0.0), (60.0, 1, 1.0, 0.0)],
                       ['t_s', 'group_step', 'cwnd_mult', 's0'])
            os.utime(path, (now + 100 * e + 60, now + 100 * e + 60))
        for name, mtime in (('ma_dreamer_5_cwnd_model.pt', self.ckpt_time),
                            ('ma_dreamer_cwnd_model.pt', self.ckpt_time)):
            (root / 'checkpoints' / name).write_bytes(b'x')
            os.utime(root / 'checkpoints' / name, (mtime, mtime))

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_episodes_started_after_the_checkpoint(self):
        index = R.episode_index(self.root)
        run = R.load_run(self.root, index)
        self.assertEqual(run.skip, '')
        ckpts = R.checkpoints(run)
        # the rolling checkpoint is a copy of the numbered one
        self.assertEqual([c.tag for c in ckpts], ['ep000005'])
        eps = R.held_out(run, ckpts[0], index, 100)
        # episode 10 ends after the write but began at it (1000), so 11 is first
        self.assertEqual(eps[0], 11)
        rolling = R.Checkpoint('x', None, self.ckpt_time)
        self.assertEqual(R.held_out(run, rolling, index, 100)[0], 11)
        late = R.Checkpoint('x', 9, self.ckpt_time)     # index rule: 9 + n_parallel
        self.assertEqual(R.held_out(run, late, index, 100)[0], 11)
        later = R.Checkpoint('x', 12, self.ckpt_time)
        self.assertEqual(R.held_out(run, later, index, 100)[0], 14)

    def test_snapshot_is_found_and_tagged(self):
        index = R.episode_index(self.root)
        run = R.load_run(self.root, index)
        os.utime(self.root / 'checkpoints' / 'ma_dreamer_cwnd_model.pt',
                 (self.ckpt_time + 50, self.ckpt_time + 50))
        out = pathlib.Path(self.tmp.name) / 'out'
        self.assertIsNone(R.take_snapshot(run, out, index))     # finished run: no copy
        newest = self.root / 'episodes' / 'ma_dreamer_state_ep000019_a0.csv'
        os.utime(newest, None)                                   # still writing episodes
        snap = R.take_snapshot(run, out, index)
        self.assertTrue(snap.tag.startswith('snap-'))
        self.assertEqual(os.path.getmtime(snap.path), self.ckpt_time + 50)
        tags = [c.tag for c in R.checkpoints(run, out)]
        self.assertIn(snap.tag, tags)
        self.assertNotIn('rolling', tags)       # identical to the snapshot


if __name__ == '__main__':
    unittest.main()
