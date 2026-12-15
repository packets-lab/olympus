import collections
import os
import random
import unittest
from unittest import mock

import yaml


from olympus import orchestrator


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCENARIO = os.path.join(
    _ROOT,
    '..', 'olympus', 'configs', 'environments',
    'mininet',
    'multiflow_interleave_rtt_fairness_mix.yaml',
)


class RttFairnessMixEnvironmentTest(unittest.TestCase):
    def _pool(self):
        cfg = {'environment': {
            'type': 'mininet',
            'environment_setup': 'multiflow_interleave_rtt_fairness_mix',
        }}
        return orchestrator._build_pool_marl(cfg)[0]

    def test_pool_has_exact_5_45_50_mix(self):
        pool = self._pool()
        counts = collections.Counter(
            episode['rtt_episode_class'] for episode in pool)

        # 100 curriculum slots x 14 schedules x 3 BDP multipliers.
        self.assertEqual(len(pool), 4200)
        self.assertEqual(counts, {
            'solo': 210,
            'same_rtt': 1890,
            'different_rtt': 2100,
        })
        for start in range(0, len(pool), 100):
            block_counts = collections.Counter(
                episode['rtt_episode_class']
                for episode in pool[start:start + 100])
            self.assertEqual(block_counts, {
                'solo': 5,
                'same_rtt': 45,
                'different_rtt': 50,
            })
        self.assertEqual(
            [pool[start]['bdp_mult'] for start in range(0, 300, 100)],
            [0.1, 1.0, 10.0],
        )
        self.assertTrue(all(
            episode['flows'] == 1
            for episode in pool
            if episode['rtt_episode_class'] == 'solo'))
        self.assertTrue(all(
            episode['flows'] in (2, 3, 4)
            for episode in pool
            if episode['rtt_episode_class'] != 'solo'))

    def test_realized_rtts_match_class_and_never_exceed_200_ms(self):
        for index, raw in enumerate(self._pool()):
            episode = orchestrator.materialize_episode_config(
                raw, rng=random.Random(index), episode=index)
            delays = orchestrator._per_flow_rtt_delays(
                episode['flows'], episode['delay'], episode, {},
                random.Random(index + 10_000))

            self.assertEqual(len(delays), episode['flows'])
            self.assertLessEqual(max(delays), 200.0)
            episode_class = episode['rtt_episode_class']
            if episode_class in ('solo', 'same_rtt'):
                self.assertEqual(len(set(delays)), 1)
            else:
                self.assertEqual(len(set(delays)), episode['flows'])

            for flow_delay in delays:
                schedule = orchestrator._flow_link_schedule(
                    episode['link_schedule'], episode['delay'], flow_delay)
                realized = [
                    float(event['delay'])
                    for event in schedule
                    if event.get('delay') is not None
                ]
                if realized:
                    self.assertLessEqual(max(realized), 200.0)

    def test_spread_uses_full_exponential_ladder_with_schedule_headroom(self):
        episode = {
            'per_flow_rtt_mode': 'spread',
            'per_flow_rtt_spread_multipliers': [1, 2, 4, 8],
            'per_flow_rtt_spread_shuffle': False,
            'per_flow_rtt_max_ms': 200,
            'link_schedule': [{'t': 15, 'delay': 200}],
        }
        delays = orchestrator._per_flow_rtt_delays(
            4, 100, episode, {}, random.Random(7))
        self.assertEqual(delays, [12.5, 25.0, 50.0, 100.0])

    def test_yaml_declares_integer_percentages_totalling_100(self):
        with open(_SCENARIO) as stream:
            scenario = yaml.safe_load(stream)
        mix = scenario['sweep']['episode_mix']
        self.assertEqual(sum(item['percent'] for item in mix), 100)
        self.assertEqual(
            scenario['sweep']['per_flow_rtt_max_ms'], 200)
        self.assertEqual(
            scenario['sweep']['bdp_mult'],
            [0.1, 1, 10])

    def test_70_25_5_variant_has_exact_mix_and_same_episode_rules(self):
        cfg = {'environment': {
            'type': 'mininet',
            'environment_setup': 'multiflow_interleave_rtt_fairness_mix_70_25_5',
        }}
        pool = orchestrator._build_pool_marl(cfg)[0]
        self.assertEqual(len(pool), 4200)
        for start in range(0, len(pool), 100):
            self.assertEqual(collections.Counter(
                episode['rtt_episode_class']
                for episode in pool[start:start + 100]), {
                    'solo': 5, 'same_rtt': 25, 'different_rtt': 70,
                })
        solo_schedules = set()
        for index, raw in enumerate(pool):
            episode = orchestrator.materialize_episode_config(
                raw, rng=random.Random(index), episode=index)
            delays = orchestrator._per_flow_rtt_delays(
                episode['flows'], episode['delay'], episode, {},
                random.Random(index))
            if episode['rtt_episode_class'] == 'solo':
                self.assertEqual(episode['flows'], 1)
                self.assertEqual(episode['agent_join_pattern'], 'random')
                self.assertEqual(episode['flow_lifetime_pattern'], 'random')
                solo_schedules.add(bool(episode['link_schedule']))
            elif episode['rtt_episode_class'] == 'same_rtt':
                self.assertEqual(len(set(delays)), 1)
            else:
                self.assertEqual(len(set(delays)), episode['flows'])
            self.assertLessEqual(max(delays), 200)
        # Solo episodes inherit both dynamic and static schedules, just as
        # in the normal curriculum; no class-specific schedule override.
        self.assertEqual(solo_schedules, {False, True})

    def test_70_25_5_scenario_differs_only_in_class_percentages(self):
        with open(_SCENARIO) as stream:
            baseline = yaml.safe_load(stream)
        path = os.path.join(os.path.dirname(_SCENARIO),
                            'multiflow_interleave_rtt_fairness_mix_70_25_5.yaml')
        with open(path) as stream:
            variant = yaml.safe_load(stream)
        expected = {'solo': 5, 'same_rtt': 25, 'different_rtt': 70}
        self.assertEqual({entry['name']: entry['percent']
                          for entry in variant['sweep']['episode_mix']}, expected)
        for normal, changed in zip(baseline['sweep']['episode_mix'],
                                   variant['sweep']['episode_mix']):
            changed['percent'] = normal['percent']
        for key in ('name', 'description'):
            variant[key] = baseline[key]
        self.assertEqual(variant, baseline)


    def test_static_link_preserves_headroom_queue_and_absolute_changes(self):
        source = {
            'bw': 80, 'delay': 100, 'duration': 120, 'bdp_mult': 10,
            'flows': 4, 'per_flow_rtt_mode': 'spread',
            'per_flow_rtt_spread_shuffle': False,
            'per_flow_rtt_max_ms': 200,
            'static_link_sampling': 'time_weighted',
            'link_schedule': [
                {'t': 15, 'bw': 40, 'delay': 50},
                {'t': 30, 'bw': 160, 'delay': 200},
            ],
        }
        for time, bw, delay, rtts in (
                (0, 80, 100, [12.5, 25, 50, 100]),
                (15, 40, 50, [6.25, 12.5, 25, 50]),
                (30, 160, 200, [25, 50, 100, 200])):
            rng = mock.Mock(wraps=random.Random(1))
            rng.random.return_value = time / 120
            frozen = orchestrator.materialize_episode_config(source, rng=rng)
            self.assertEqual((frozen['bw'], frozen['delay']), (bw, delay))
            self.assertEqual(frozen['per_flow_delays'], rtts)
            self.assertEqual(frozen['qsize'],
                             orchestrator._episode_buffer_bytes(source))
            self.assertEqual(frozen['link_schedule'], [])
            self.assertIsNone(orchestrator._per_flow_rtt_delays(
                4, delay, frozen, {}, random.Random(1)))
            self.assertEqual(
                orchestrator.materialize_episode_config(frozen), frozen)
        self.assertEqual(source['per_flow_rtt_mode'], 'spread')
        self.assertEqual(len(source['link_schedule']), 2)

    def test_static_link_weights_plateau_duration_and_carries_partial_events(self):
        source = {
            'bw': 80, 'delay': 100, 'duration': 120,
            'static_link_sampling': 'time_weighted',
            'link_schedule': [
                {'t': 15, 'bw': 40}, {'t': 30, 'delay': 50}],
        }
        counts = collections.Counter()
        for second in range(120):
            rng = mock.Mock(wraps=random.Random(1))
            rng.random.return_value = (second + 0.5) / 120
            frozen = orchestrator.materialize_episode_config(source, rng=rng)
            counts[frozen['bw'], frozen['delay']] += 1
        self.assertEqual(counts, {(80, 100): 15, (40, 100): 15, (40, 50): 90})



if __name__ == '__main__':
    unittest.main()
