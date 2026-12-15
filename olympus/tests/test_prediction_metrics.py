import csv
import importlib
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from olympus.common.prediction_metrics import PredictionMetrics


def symlog(value):
    return value.sign() * value.abs().log1p()


class ToyRSSM(nn.Module):
    """Known dynamics: each incoming action adds to that flow's observation."""
    def __init__(self, width):
        super().__init__()
        self.width = width

    def initial(self, batch_size, device):
        h = torch.zeros(batch_size, self.width, device=device)
        return h, torch.zeros_like(h)

    def step(self, h, z, action, embed, sample=True):
        return embed, z, None, None

    def imagine_step(self, h, z, action, sample=True):
        assert not sample
        padding = h.new_zeros(h.shape[0], h.shape[1] - action.shape[1])
        return h + torch.cat([action, padding], dim=-1), z


class ToyWorld(nn.Module):
    def __init__(self, agents=1, joint=False, shared_reward=False):
        super().__init__()
        self.agents = agents
        self.joint = joint
        self.shared_reward = shared_reward
        self.encoder = nn.Identity()
        self.rssm = ToyRSSM(agents * (2 if joint else 1))
        # The toy reward head returns its expected symlog value directly.
        self.twohot_reward = SimpleNamespace(expectation=lambda logits: logits)

    def decoder(self, h, z):
        return symlog(h)

    def reward_head(self, h, z):
        values = h[:, :self.agents]
        if self.joint:
            values = values * h[:, self.agents:]
            return symlog(values.sum(-1) if self.shared_reward else values)
        return symlog(values.squeeze(-1))

    def pack_joint_state(self, states, mask):
        return torch.cat([states.flatten(2), mask], dim=-1)


class PredictionMetricsTest(unittest.TestCase):
    def setUp(self):
        self.options = dict(prediction_warmup=2, prediction_horizons=[1, 3, 50])
        self.metrics = PredictionMetrics(self.options)
        self.local = ToyWorld()
        self.global_world = ToyWorld(agents=2, joint=True)
        actions = torch.arange(6, dtype=torch.float32)[None, :, None, None]
        actions = actions.expand(2, 6, 2, 1).clone()
        self.actions = actions
        self.states = actions.cumsum(dim=1)
        self.rewards = self.states.squeeze(-1).clone()
        self.mask = torch.ones(2, 6, 2)
        self.dones = torch.zeros(2, 6)

    def measure(self, shared=False):
        world = (ToyWorld(agents=2, joint=True, shared_reward=True)
                 if shared else self.global_world)
        team = self.rewards.sum(-1) if shared else self.rewards
        return self.metrics.measure(
            self.local, world, self.states, self.actions, self.rewards,
            team, self.dones, self.mask)

    def test_exact_forecast_uses_incoming_actions_and_beats_persistence(self):
        for shared in (False, True):
            result = self.measure(shared)
            for world, count in [('local', 4), ('global', 2)]:
                for horizon in (1, 3):
                    self.assertAlmostEqual(result[f'pred_{world}_state_rmse_h{horizon}'], 0)
                    self.assertAlmostEqual(result[f'pred_{world}_reward_mae_h{horizon}'], 0, places=5)
                    self.assertGreater(result[f'pred_{world}_persistence_rmse_h{horizon}'], 0)
                    self.assertEqual(result[f'pred_{world}_n_h{horizon}'], count)
                self.assertTrue(math.isnan(result[f'pred_{world}_state_rmse_h50']))
                self.assertEqual(result[f'pred_{world}_n_h50'], 0)

    def test_future_observations_cannot_correct_the_forecast(self):
        self.states[:, 2] += 100
        result = self.measure()
        for world in ('local', 'global'):
            self.assertGreater(result[f'pred_{world}_state_rmse_h1'], 0)
            # The corrupted first target was never fed into the RSSM.
            self.assertAlmostEqual(result[f'pred_{world}_state_rmse_h3'], 0)

    def test_masks_exclude_gaps_and_terminal_boundaries(self):
        for terminal in (False, True):
            with self.subTest(terminal=terminal):
                self.mask.fill_(1)
                self.dones.zero_()
                if terminal:
                    self.dones[:, 3] = 1
                else:
                    self.mask[:, 3, 1] = 0  # returns next tick: still invalid
                result = self.measure()
                self.assertEqual(result['pred_global_n_h1'], 2)
                self.assertEqual(result['pred_global_n_h3'], 0)
                self.assertEqual(result['pred_local_n_h3'], 0)

    def test_padding_excluded_but_starved_present_flows_are_counted(self):
        self.mask[:, :, 1] = 0
        # Padding is irrelevant to the score, even with arbitrary large values.
        self.states[:, :, 1] = 1e5
        self.states[:, :, 0] = 0
        self.actions[:, :, 0] = 0
        self.rewards[:, :, 0] = 0
        result = self.measure()
        self.assertEqual(result['pred_local_n_h3'], 2)
        self.assertEqual(result['pred_global_n_h3'], 2)
        self.assertAlmostEqual(result['pred_global_state_rmse_h3'], 0)
        self.assertAlmostEqual(result['pred_global_reward_mae_h3'], 0)

    def test_real_models_do_not_change_rng_parameters_or_training_modes(self):
        from olympus.algorithms.ma_dreamer.model import (
            LocalWorldModel, GlobalWorldModel,
        )
        local = LocalWorldModel(state_dim=1, hidden=8, embed_dim=4,
                                h_dim=8, latent_groups=2, latent_classes=2)
        world = GlobalWorldModel(
            max_agents=2, state_dim=1, hidden=8, embed_dim=4, h_dim=8,
            latent_groups=2, latent_classes=2, local_h_dim=8,
            local_latent_groups=2, local_latent_classes=2)
        local.encoder.eval()
        modes = [m.training for w in (local, world) for m in w.modules()]
        parameters = [p.detach().clone() for w in (local, world) for p in w.parameters()]
        rng = torch.get_rng_state().clone()
        args = (local, world, self.states, self.actions, self.rewards,
                self.rewards, self.dones, self.mask)
        first = self.metrics.measure(*args)
        second = self.metrics.measure(*args)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(modes, [m.training for w in (local, world) for m in w.modules()])
        for old, parameter in zip(parameters, [p for w in (local, world) for p in w.parameters()]):
            self.assertTrue(torch.equal(old, parameter))
            self.assertIsNone(parameter.grad)
        for key, value in first.items():
            if not math.isnan(value):
                self.assertEqual(value, second[key])


class PredictionLoggingTest(unittest.TestCase):
    def test_learner_logs_forecasts_and_preserve_old_csv(self):
        for name in ('ma_dreamer',):
            with self.subTest(implementation=name), tempfile.TemporaryDirectory() as directory:
                module = importlib.import_module(f'olympus.algorithms.{name}.learner')
                path = Path(directory) / 'learner_metrics.csv'
                original = 'step,old_metric\n100,0.5\n'
                path.write_text(original)
                cfg = {
                    'training': dict(
                        batch_size=1, seq_len=6, min_replay=1, horizon=2,
                        hidden=8, reward_bins=15, value_bins=15,
                        checkpoint='', log_path=str(path),
                        prediction_warmup=2, prediction_horizons=[1, 3]),
                    'agent': dict(hidden=8, embed_dim=4, h_dim=8,
                                  latent_groups=2, latent_classes=2,
                                  global_hidden=8, global_embed_dim=4,
                                  global_h_dim=8, global_latent_groups=2,
                                  global_latent_classes=2),
                    'sweep': {'flows': [2]},
                }
                states = np.full((1, 6, 2, module.STATE_DIM), 0.2, np.float32)
                batch = dict(state=states, action=np.zeros((1, 6, 2, 1), np.float32),
                             local_reward=np.ones((1, 6, 2), np.float32),
                             avg_throughput=np.ones((1, 6, 2), np.float32),
                             done=np.zeros((1, 6), np.float32),
                             mask=np.ones((1, 6, 2), np.float32))
                with mock.patch('torch.cuda.is_available', return_value=False):
                    learner = module.Learner(cfg, port=0, authkey=b'test', start_manager=False)
                try:
                    with mock.patch.object(learner.buf, 'sample_chunks', return_value=batch):
                        self.assertTrue(learner._update())
                        learner.step = 10
                        self.assertTrue(learner._update())
                finally:
                    learner.stop()
                self.assertEqual(Path(str(path) + '.pre_prediction_metrics').read_text(), original)
                with path.open() as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 2)
                self.assertNotIn(None, rows[0])  # header and row widths match
                self.assertTrue(math.isfinite(float(rows[0]['pred_global_state_rmse_h3'])))
                self.assertEqual(int(rows[0]['pred_local_n_h3']), 2)
                self.assertTrue(math.isnan(float(rows[1]['pred_global_state_rmse_h3'])))
                self.assertEqual(int(rows[1]['pred_global_n_h3']), 0)


if __name__ == '__main__':
    unittest.main()
