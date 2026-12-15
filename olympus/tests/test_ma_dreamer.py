import os
import csv
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from olympus.algorithms.ma_dreamer.learner import (
    JointReplayBuffer,
    Learner,
)
from olympus.algorithms.ma_dreamer.model import (
    Experience,
    STATE_DIM,
)
from olympus.plots.multi_flow_episode_plot import (
    _aligned_matrix,
    _r_fair_matrix,
    plot as plot_multi_flow_episode,
)
from olympus import orchestrator
from olympus.common.marl_team_reward import (
    r_fair_from_avg_throughput,
    team_reward,
    team_reward_options,
    MA_DREAMER_CREDIT_FORMULA,
    TEAM_REWARD_FORMULA,
    assert_team_reward_checkpoint_compatible,
    over_share_fraction,
    per_agent_credit_reward,
)

def _experience(agent_id, group_step, throughput, reward=5.0):
    state = np.full(STATE_DIM, group_step + agent_id, dtype=np.float32)
    next_state = state + 0.25
    return Experience(
        state=state,
        action=0.1 * (agent_id + 1),
        reward=reward,
        next_state=next_state,
        avg_throughput=throughput,
        agent_id=agent_id,
        group_id='group',
        group_step=group_step,
        done=False,
        traj_id=f'group_agent{agent_id}',
        step_in_traj=group_step,
    )


class FairnessMetricTest(unittest.TestCase):
    def test_plot_alignment_uses_absolute_time_and_each_flow_lifetime(self):
        traces = [
            {'data': {
                't_s': np.asarray([0.0, 2.0]),
                'avg_thr_mbps': np.asarray([10.0, 12.0]),
            }},
            {'data': {
                't_s': np.asarray([1.0, 3.0]),
                'avg_thr_mbps': np.asarray([20.0, 22.0]),
            }},
        ]

        times, throughput = _aligned_matrix(traces, 'avg_thr_mbps')

        np.testing.assert_allclose(times, [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(
            throughput,
            [[10.0, 10.0, 12.0, np.nan],
             [np.nan, 20.0, 20.0, 22.0]],
            equal_nan=True,
        )
        np.testing.assert_allclose(
            np.nansum(throughput, axis=0), [10.0, 30.0, 32.0, 22.0])

    def test_plot_fairness_excludes_flows_outside_their_lifetime(self):
        throughput = np.asarray([
            [10.0, 10.0, np.nan],
            [np.nan, 10.0, 20.0],
        ])

        np.testing.assert_allclose(_r_fair_matrix(throughput), 0.0)

    def test_cv_metric_uses_average_throughput(self):
        self.assertAlmostEqual(
            float(r_fair_from_avg_throughput(
                np.asarray([10.0, 10.0]))),
            0.0,
        )
        self.assertAlmostEqual(
            float(r_fair_from_avg_throughput(
                np.asarray([20.0, 0.0]))),
            1.0,
        )
        self.assertAlmostEqual(
            float(r_fair_from_avg_throughput(
                np.asarray([10.0, 10.0, 100.0]),
                np.asarray([1.0, 1.0, 0.0]))),
            0.0,
        )

    def test_cv_and_over_share_are_agent_count_invariant(self):
        two_flows = np.asarray([15.0, 5.0])
        four_flows = np.asarray([15.0, 5.0, 15.0, 5.0])

        self.assertAlmostEqual(
            float(r_fair_from_avg_throughput(two_flows)), 0.5)
        self.assertAlmostEqual(
            float(r_fair_from_avg_throughput(four_flows)), 0.5)
        np.testing.assert_allclose(
            over_share_fraction(two_flows), [0.5, 0.0])
        np.testing.assert_allclose(
            over_share_fraction(four_flows), [0.5, 0.0, 0.5, 0.0])

        torch_two = torch.tensor(two_flows)
        torch_four = torch.tensor(four_flows)
        self.assertAlmostEqual(
            float(r_fair_from_avg_throughput(torch_two)), 0.5)
        self.assertAlmostEqual(
            float(r_fair_from_avg_throughput(torch_four)), 0.5)

    def test_team_reward_scales_mean_utility_by_fairness(self):
        local_reward = torch.tensor([[8.0, 12.0]])
        avg_throughput = torch.tensor([[15.0, 5.0]])
        mask = torch.ones_like(local_reward)
        reward, fairness, discount = team_reward(
            local_reward,
            avg_throughput,
            mask,
            fairness_weight=1.0,
        )
        self.assertAlmostEqual(float(fairness.item()), 0.5)
        self.assertAlmostEqual(float(discount.item()), 0.5)
        self.assertAlmostEqual(float(reward.item()), 5.0)

        np_reward, np_fairness, np_discount = team_reward(
            local_reward.numpy(), avg_throughput.numpy(), mask.numpy(),
            fairness_weight=1.0)
        np.testing.assert_allclose(np_reward, [5.0])
        np.testing.assert_allclose(np_fairness, [0.5])
        np.testing.assert_allclose(np_discount, [0.5])

    def test_plot_metric_matches_training_metric(self):
        throughputs = np.asarray(
            [[10.0, 20.0], [10.0, 0.0]], dtype=np.float32)
        plotted = _r_fair_matrix(throughputs)
        expected = r_fair_from_avg_throughput(throughputs.T)
        np.testing.assert_allclose(plotted, expected, atol=1e-7)






class TeamRewardTest(unittest.TestCase):
    def test_per_agent_credit_retains_agent_dimension(self):
        local = torch.tensor([[25.0, 12.5]])
        throughput = torch.tensor([[75.0, 25.0]])
        rewards, fairness, fair_discount, credit_discount = (
            per_agent_credit_reward(
                local,
                throughput,
                torch.ones_like(local),
                fairness_weight=0.75,
                min_reward_fraction=0.1,
                credit_local_weight=0.5,
                credit_over_share_weight=0.5,
            )
        )
        self.assertEqual(rewards.shape, local.shape)
        self.assertAlmostEqual(float(fairness.item()), 0.5)
        self.assertAlmostEqual(float(credit_discount[0, 0]), 0.25)
        self.assertEqual(float(credit_discount[0, 1]), 0.0)
        self.assertGreaterEqual(float(rewards.min()), 0.0)
        self.assertAlmostEqual(float(fair_discount.item()), 0.375)

    def test_fair_allocation_keeps_full_mean_reward(self):
        local = np.asarray([[25.0, 25.0]])
        throughput = np.asarray([[50.0, 50.0]])
        reward, fairness, discount = team_reward(
            local, throughput, np.ones_like(local))
        np.testing.assert_allclose(reward, [25.0])
        np.testing.assert_allclose(fairness, [0.0])
        np.testing.assert_allclose(discount, [0.0])

    def test_maximum_fairness_discount_keeps_configured_fraction(self):
        local = torch.tensor([[8.0, 12.0]])
        throughput = torch.tensor([[20.0, 0.0]])
        reward, fairness, discount = team_reward(
            local, throughput, torch.ones_like(local),
            fairness_weight=2.0, min_reward_fraction=0.1)
        self.assertAlmostEqual(float(fairness.item()), 1.0)
        self.assertAlmostEqual(float(discount.item()), 0.9)
        self.assertAlmostEqual(float(reward.item()), 1.0, places=6)

    def test_single_flow_has_no_fairness_discount(self):
        reward, fairness, discount = team_reward(
            np.asarray([[7.0, 99.0]]),
            np.asarray([[10.0, 0.0]]),
            np.asarray([[1.0, 0.0]]),
        )
        np.testing.assert_allclose(reward, [7.0])
        np.testing.assert_allclose(fairness, [0.0])
        np.testing.assert_allclose(discount, [0.0])

    def test_removed_reward_settings_are_rejected(self):
        for key in (
                'fairness_cap', 'over_weight', 'penalty_floor',
                'penalty_mode', 'per_agent_credit', 'team_alpha'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                team_reward_options({key: 1})

    def test_legacy_reward_checkpoint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'start a fresh run'):
            assert_team_reward_checkpoint_compatible({})
        with self.assertRaisesRegex(ValueError, 'start a fresh run'):
            assert_team_reward_checkpoint_compatible(
                {'team_reward_formula':
                 'ma_dreamer_bounded_per_agent_credit_v1'},
                expected=MA_DREAMER_CREDIT_FORMULA,
            )
        assert_team_reward_checkpoint_compatible({
            'team_reward_formula': TEAM_REWARD_FORMULA,
        })


class MultiFlowPlotTest(unittest.TestCase):
    def test_staggered_trace_lengths_plot(self):
        columns = [
            't_s', 'option', 'cwnd_mult', 'cwnd',
            'avg_thr_mbps', 'avg_urtt_ms', 'srtt_ms', 'min_rtt_ms',
            'loss_ratio', 'reward', 'kalman_rtt_ms',
            'act_mu', 'act_sig', 'agent_id',
            'fair_bw_mbps', 'active_flows',
        ]
        with tempfile.TemporaryDirectory() as directory:
            base = os.path.join(directory, 'state.csv')
            for agent_id, times in enumerate(
                    ([0.0, 0.02, 0.04, 0.06], [0.02, 0.04, 0.06])):
                path = os.path.join(directory, f'state_a{agent_id}.csv')
                with open(path, 'w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=columns)
                    writer.writeheader()
                    for t_s in times:
                        writer.writerow({
                            't_s': t_s,
                            'option': 0,
                            'cwnd_mult': 1.0,
                            'cwnd': 20,
                            'avg_thr_mbps': 20.0,
                            'avg_urtt_ms': 20.0,
                            'srtt_ms': 20.0,
                            'min_rtt_ms': 20.0,
                            'loss_ratio': 0.0,
                            'reward': 25.0,
                            'kalman_rtt_ms': 20.0,
                            'act_mu': 0.0,
                            'act_sig': 0.1,
                            'agent_id': agent_id,
                            'fair_bw_mbps': 20.0,
                            'active_flows': 2,
                        })
            output = os.path.join(directory, 'episode.pdf')
            result = plot_multi_flow_episode(
                base, output, bw=40.0, delay=20.0, n_agents=2)
            self.assertAlmostEqual(result, 175.0)
            self.assertTrue(os.path.exists(output))


class TcpCongestionControlPreflightTest(unittest.TestCase):
    def test_available_cc_passes_without_loading_module(self):
        with mock.patch.object(
                orchestrator, '_available_tcp_cc',
                return_value={'cubic', 'astraea'}), mock.patch.object(
                    orchestrator.subprocess, 'run') as run:
            orchestrator._ensure_tcp_cc('astraea')
        run.assert_not_called()

    def test_missing_cc_fails_before_run_for_unprivileged_user(self):
        with mock.patch.object(
                orchestrator, '_available_tcp_cc',
                return_value={'cubic'}), mock.patch.object(
                    orchestrator.os, 'geteuid', return_value=1000):
            with self.assertRaisesRegex(
                    SystemExit, "TCP congestion control 'astraea'"):
                orchestrator._ensure_tcp_cc('astraea')

    def test_root_autoloads_astraea_module(self):
        completed = mock.Mock(returncode=0, stdout='')
        with mock.patch.object(
                orchestrator, '_available_tcp_cc',
                side_effect=[{'cubic'}, {'cubic', 'astraea'}]), \
                mock.patch.object(
                    orchestrator.os, 'geteuid', return_value=0), \
                mock.patch.object(
                    orchestrator.os.path, 'exists', return_value=True), \
                mock.patch.object(
                    orchestrator.subprocess, 'run',
                    return_value=completed) as run:
            orchestrator._ensure_tcp_cc('astraea')
        self.assertEqual(run.call_args.args[0][0], 'insmod')


class FlowCountTest(unittest.TestCase):
    def test_training_flow_counts_are_not_silently_capped(self):
        self.assertEqual(
            orchestrator._flow_values([2, 4, 5, 7]),
            [2, 4, 5, 7],
        )

    def test_evaluation_flow_count_is_not_capped(self):
        self.assertEqual(orchestrator._execution_flow_value(5), 5)
        self.assertEqual(orchestrator._execution_flow_value(7), 7)


class FlowTimingTest(unittest.TestCase):
    def test_random_lifetimes_create_departures_and_keep_one_flow(self):
        duration = 120.0
        starts, lifetimes = orchestrator._flow_timings(
            4,
            duration,
            {
                'agent_join_pattern': 'random',
                'agent_join_max_frac': 0.2,
                'flow_lifetime_pattern': 'random',
                'flow_lifetime_min_frac': 0.25,
                'flow_lifetime_max_frac': 0.8,
                'flow_lifetime_keep_one': True,
            },
            {},
            random.Random(7),
        )
        available = [duration - start for start in starts]
        self.assertEqual(starts[0], 0.0)
        self.assertTrue(all(0.0 <= start <= 24.0 for start in starts))
        self.assertTrue(all(
            1.0 <= lifetime <= window
            for lifetime, window in zip(lifetimes, available)
        ))
        self.assertTrue(any(
            lifetime == window
            for lifetime, window in zip(lifetimes, available)
        ))
        self.assertTrue(any(
            lifetime < window
            for lifetime, window in zip(lifetimes, available)
        ))

    def test_explicit_benchmark_lifetimes_override_random_sampling(self):
        starts, lifetimes = orchestrator._flow_timings(
            2,
            345.0,
            {
                'start_delays': [0.0, 45.0],
                'flow_durations': [345.0, 300.0],
                'flow_lifetime_pattern': 'random',
            },
            {},
            random.Random(1),
        )
        self.assertEqual(starts, [0.0, 45.0])
        self.assertEqual(lifetimes, [345.0, 300.0])


class JointReplayTest(unittest.TestCase):
    def test_late_joining_agent_is_masked(self):
        replay = JointReplayBuffer(max_transitions=100)
        for step in range(4):
            replay.push(_experience(0, step, throughput=10.0 + step))
        for step in range(2, 4):
            replay.push(_experience(1, step, throughput=20.0 + step))

        with mock.patch(
                'olympus.algorithms.ma_dreamer.learner.random.choice',
                side_effect=lambda values: values[0]), \
             mock.patch(
                'olympus.algorithms.ma_dreamer.learner.random.randrange',
                return_value=0):
            batch = replay.sample_chunks(
                batch_size=1, seq_len=4, max_agents=2)

        self.assertIsNotNone(batch)
        np.testing.assert_array_equal(
            batch['mask'][0, :, 1],
            np.asarray([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
        )
        self.assertEqual(batch['avg_throughput'][0, 2, 1], 22.0)


class LearnerUpdateTest(unittest.TestCase):
    def _run_update(self, directory, rng, reward_extra=None):
        config = {
                'training': {
                    'batch_size': 1,
                    'seq_len': 4,
                    'min_replay': 1,
                    'replay_capacity': 100,
                    'updates_per_step': 1,
                    'save_every': 0,
                    'param_broadcast_every': 1,
                    'grad_clip': 100.0,
                    'horizon': 3,
                    'actor_warmup_steps': 0,
                    'reward_bins': 31,
                    'value_bins': 31,
                    'checkpoint': os.path.join(directory, 'model.pt'),
                    'log_path': '',
                },
                'agent': {
                    'hidden': 32,
                    'embed_dim': 16,
                    'h_dim': 32,
                    'latent_groups': 2,
                    'latent_classes': 4,
                    'global_hidden': 32,
                    'global_embed_dim': 16,
                    'global_h_dim': 32,
                    'global_latent_groups': 2,
                    'global_latent_classes': 4,
                },
                'reward': {
                    'fairness_weight': 0.75,
                    'min_reward_fraction': 0.1,
                },
                'sweep': {'flows': [2]},
        }
        if reward_extra:
            config['reward'].update(reward_extra)
        learner = Learner(
            config,
            port=0,
            authkey=b'0123456789abcdef',
            start_manager=False,
        )
        try:
            for step in range(8):
                for agent_id in range(2):
                    state = rng.random(STATE_DIM, dtype=np.float32)
                    next_state = rng.random(
                        STATE_DIM, dtype=np.float32)
                    learner.buf.push(Experience(
                        state=state,
                        action=float(rng.uniform(-1.0, 1.0)),
                        reward=float(rng.uniform(0.0, 10.0)),
                        next_state=next_state,
                        avg_throughput=float(
                            (agent_id + 1) * 1e6 + step * 1000),
                        agent_id=agent_id,
                        group_id='group',
                        group_step=step,
                        done=False,
                        traj_id=f'group_agent{agent_id}',
                        step_in_traj=step,
                    ))
            self.assertTrue(learner._update())
            for module in (
                    learner.local_world,
                    learner.global_world,
                    learner.actor,
                    learner.critic):
                self.assertTrue(all(
                    torch.isfinite(parameter).all()
                    for parameter in module.parameters()))
        finally:
            learner.stop()
        return learner

    def test_credit_imagination_update_is_finite(self):
        torch.manual_seed(2)
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as directory:
            learner = self._run_update(directory, rng)
            self.assertEqual(learner.fairness_weight, 0.75)
            self.assertEqual(learner.min_reward_fraction, 0.1)
            self.assertEqual(learner.credit_local_weight, 0.5)
            self.assertEqual(learner.credit_over_share_weight, 0.5)
            self.assertEqual(
                learner.global_world.reward_dim, learner.max_agents)
            checkpoint = torch.load(
                os.path.join(directory, 'model.pt'),
                map_location='cpu', weights_only=False)
            self.assertEqual(checkpoint['algorithm'], 'ma_dreamer')
            self.assertEqual(
                checkpoint['team_reward_formula'],
                MA_DREAMER_CREDIT_FORMULA)
            self.assertEqual(checkpoint['credit_local_weight'], 0.5)
            self.assertEqual(checkpoint['credit_over_share_weight'], 0.5)

    def test_removed_per_agent_credit_is_rejected(self):
        torch.manual_seed(2)
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self._run_update(
                    directory, rng,
                    reward_extra={'per_agent_credit': True})


class PerFlowDelayChangeTest(unittest.TestCase):
    """change_link(delay=X) in per-flow-RTT mode scales each flow's own delay."""

    def _env(self):
        from olympus.environments.mininet.env import MininetEnv
        return MininetEnv(
            n=3, bw=50, delay=50.0, duration=10,
            per_flow_delays=[10.0, 0.0, 200.0])

    def test_scales_each_flow_from_its_own_base(self):
        env = self._env()
        changes = []
        with mock.patch(
                'olympus.environments.mininet.env._change_delay',
                side_effect=lambda node, intf, d, loss=None:
                changes.append((intf, d))), \
             mock.patch.object(
                env, '_ci_s1_intf',
                side_effect=lambda i: (object(), f'c{i}-eth0')), \
             mock.patch.object(
                env, '_s2s3_intfs',
                return_value=(object(), 's2-eth', object(), 's3-eth')), \
             mock.patch('olympus.environments.mininet.env._change_bw'):
            env.change_link(delay=100.0)  # 2x the 50ms episode base
            env.change_link(delay=25.0)   # then 0.5x of base, not compounded
        self.assertEqual(changes, [
            ('c1-eth0', 20.0), ('c3-eth0', 400.0),   # zero-delay flow skipped
            ('c1-eth0', 5.0), ('c3-eth0', 100.0),
        ])

    def test_legacy_shared_link_path_unchanged(self):
        from olympus.environments.mininet.env import MininetEnv
        env = MininetEnv(n=2, bw=50, delay=50.0, duration=10)
        with mock.patch(
                'olympus.environments.mininet.env._change_delay') as chg, \
             mock.patch.object(
                env, '_s1s2_intfs',
                return_value=(object(), 's1-eth', object(), 's2-eth')), \
             mock.patch.object(
                env, '_s2s3_intfs',
                return_value=(object(), 's2-eth', object(), 's3-eth')), \
             mock.patch('olympus.environments.mininet.env._change_bw'):
            env.change_link(delay=100.0)
        chg.assert_called_once_with(mock.ANY, 's1-eth', 100.0, None)


class PerFlowRttDelaysTest(unittest.TestCase):
    def test_min_mult_one_keeps_every_flow_at_or_above_base(self):
        ecfg = {'per_flow_rtt_mult': True,
                'per_flow_rtt_mult_min': 1.0,
                'per_flow_rtt_mult_max': 4.0}
        delays = orchestrator._per_flow_rtt_delays(
            50, 50.0, ecfg, {}, random.Random(7))
        self.assertEqual(len(delays), 50)
        for d in delays:
            self.assertGreaterEqual(d, 50.0)
            self.assertLessEqual(d, 200.0)
        self.assertGreater(max(delays) - min(delays), 1.0)

    def test_fixed_mult(self):
        ecfg = {'per_flow_rtt_mult': True,
                'per_flow_rtt_mult_min': 2.0,
                'per_flow_rtt_mult_max': 2.0}
        delays = orchestrator._per_flow_rtt_delays(
            2, 50.0, ecfg, {}, random.Random(7))
        self.assertEqual(delays, [100.0, 100.0])

    def test_anchor_first_pins_flow0_to_base(self):
        ecfg = {'per_flow_rtt_mult': True,
                'per_flow_rtt_mult_min': 1.0,
                'per_flow_rtt_mult_max': 4.0,
                'per_flow_rtt_anchor_first': True}
        for seed in range(20):
            delays = orchestrator._per_flow_rtt_delays(
                4, 50.0, ecfg, {}, random.Random(seed))
            self.assertEqual(delays[0], 50.0)
            for d in delays[1:]:
                self.assertGreaterEqual(d, 50.0)
                self.assertLessEqual(d, 200.0)

    def test_anchor_first_single_flow(self):
        ecfg = {'per_flow_rtt_mult': True,
                'per_flow_rtt_anchor_first': True}
        self.assertEqual(orchestrator._per_flow_rtt_delays(
            1, 50.0, ecfg, {}, random.Random(7)), [50.0])

    def test_disabled_returns_none(self):
        self.assertIsNone(orchestrator._per_flow_rtt_delays(
            4, 50.0, {}, {}, random.Random(7)))

    def test_bins_draws_every_flow_from_the_delay_grid(self):
        ecfg = {'per_flow_rtt_bins': True,
                'per_flow_rtt_bin_range': [10, 140],
                'per_flow_rtt_bin_step': 10.0}
        grid = {float(v) for v in range(10, 150, 10)}
        seen = set()
        for seed in range(50):
            delays = orchestrator._per_flow_rtt_delays(
                5, 50.0, ecfg, {}, random.Random(seed))
            self.assertEqual(len(delays), 5)
            seen.update(delays)
        self.assertTrue(seen <= grid, seen - grid)
        self.assertGreater(len(seen), 1)

    def test_bins_take_precedence_over_mult(self):
        ecfg = {'per_flow_rtt_bins': True,
                'per_flow_rtt_bin_range': [30, 30],
                'per_flow_rtt_mult': True,
                'per_flow_rtt_mult_min': 5.0,
                'per_flow_rtt_mult_max': 5.0}
        self.assertEqual(orchestrator._per_flow_rtt_delays(
            2, 50.0, ecfg, {}, random.Random(7)), [30.0, 30.0])

    def test_bins_anchor_first_pins_flow0_to_base(self):
        ecfg = {'per_flow_rtt_bins': True,
                'per_flow_rtt_bin_range': [10, 140],
                'per_flow_rtt_bin_step': 10.0,
                'per_flow_rtt_anchor_first': True}
        delays = orchestrator._per_flow_rtt_delays(
            4, 55.0, ecfg, {}, random.Random(7))
        self.assertEqual(delays[0], 55.0)

    def test_bins_without_range_raises(self):
        with self.assertRaises(ValueError):
            orchestrator._per_flow_rtt_delays(
                2, 50.0, {'per_flow_rtt_bins': True}, {}, random.Random(7))




class FlowLinkScheduleTest(unittest.TestCase):
    def test_delay_events_rescale_to_flow_base(self):
        shared = [
            {'t': 15, 'delay': 25.0},
            {'t': 30, 'delay': 100.0, 'bw': 40.0},
            {'t': 45, 'bw': 80.0},
        ]
        scaled = orchestrator._flow_link_schedule(shared, 50.0, 200.0)
        self.assertEqual(scaled[0], {'t': 15, 'delay': 100.0})
        self.assertEqual(scaled[1], {'t': 30, 'delay': 400.0, 'bw': 40.0})
        self.assertEqual(scaled[2], {'t': 45, 'bw': 80.0})
        # Input entries must not be mutated (schedule is shared across flows).
        self.assertEqual(shared[0]['delay'], 25.0)

    def test_invalid_base_returns_schedule_unchanged(self):
        shared = [{'t': 15, 'delay': 25.0}]
        for base, flow in ((0.0, 200.0), (50.0, 0.0), (None, 200.0)):
            self.assertEqual(
                orchestrator._flow_link_schedule(shared, base, flow), shared)

    def test_empty_schedule(self):
        self.assertEqual(orchestrator._flow_link_schedule([], 50.0, 200.0), [])
        self.assertEqual(
            orchestrator._flow_link_schedule(None, 50.0, 200.0), [])


if __name__ == '__main__':
    unittest.main()
