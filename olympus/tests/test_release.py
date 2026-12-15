"""Check the shipped presets, both simulator paths and the benchmark registry offline."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import yaml

from benchmarks.run_all import PROFILES
from benchmarks.scenarios.common import _canonical_manifest
from olympus import orchestrator
from olympus.common import bench_utils, registry
from olympus.common.eval_manifest import expand_manifest, scenario_episode_count
from olympus.common.state_plugins import load_state_module
from olympus.environments import validate_scenario
from tools.weights import REGISTRY, digest, required_files

ROOT = Path(__file__).resolve().parents[2]


class ReleaseTest(unittest.TestCase):
    def test_training_presets(self):
        for path in sorted((ROOT / 'olympus/configs/training').rglob('*.yaml')):
            with self.subTest(preset=path.name):
                cfg = yaml.safe_load(path.read_text())
                self.assertIs(cfg['outputs']['plot_episodes'], True)
                self.assertEqual(cfg['outputs']['plot_every_n'], 1)
                orchestrator._activate_runtime_blocks(cfg)
                orchestrator._validate_environment_runtime_compatibility(cfg)
                orchestrator._load_environment_definition(cfg)
                orchestrator._resolve_collection_strata(cfg)
                runtime = cfg['runtime']
                name = runtime['algorithm']
                self.assertGreater(load_state_module(name, runtime['state']).STATE_DIM, 0)
                for resolve in (registry.learner_script, registry.worker_script):
                    self.assertTrue(Path(resolve(name)).is_file())

    def test_approaches(self):
        cfg = yaml.safe_load(REGISTRY.read_text())
        labels = set()
        for item in cfg['approaches']:
            label = item.get('data_folder') or item['name']
            with self.subTest(label=label):
                self.assertNotIn(label, labels)
                labels.add(label)
                bench_utils._validate_approach(item)
                for path in required_files(item):
                    self.assertFalse(path.is_absolute())
                    if 'models' not in path.parts:
                        self.assertTrue((ROOT / path).is_file(), path)
                if item.get('kind') == 'model':
                    registry.learner_script(item['algorithm'])
                    registry.reward_module(item['reward'])
                    load_state_module(item['algorithm'], item['state'])

    def test_scenario_matrices(self):
        configs = sorted((ROOT / 'olympus/configs/benchmarks/scenarios').glob('*/config.yaml'))
        self.assertEqual(len(configs), 5)
        for config in configs:
            for debug in (False, True):
                with self.subTest(suite=config.parent.name, debug=debug):
                    manifest, temporary = _canonical_manifest(config, debug)
                    try:
                        runs = expand_manifest(manifest, config.parent)
                        self.assertTrue(runs)
                        for run in runs:
                            path = Path(run['scenario_spec']['path'])
                            validate_scenario(run['environment_spec']['type'],
                                              yaml.safe_load(path.read_text()))
                            self.assertGreater(scenario_episode_count(str(path)), 0)
                    finally:
                        for path in temporary:
                            path.unlink()

    def test_weight_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / 'sample'
            sample.write_bytes(b'olympus')
            self.assertEqual(digest(sample), hashlib.sha256(b'olympus').hexdigest())

    def test_profile_defaults_and_paths(self):
        cfg = yaml.safe_load(REGISTRY.read_text())
        controllers = {item['data_folder'] for item in cfg['approaches']}
        self.assertEqual(set(cfg['profiles']), set(PROFILES))
        for name, specs in PROFILES.items():
            self.assertTrue(set(cfg['profiles'][name]) <= controllers)
            self.assertEqual(len({key for key, _, _ in specs}), len(specs))
            for key, runner, config in specs:
                with self.subTest(profile=name, experiment=key):
                    self.assertTrue(runner.is_file())
                    self.assertTrue(config.is_file())
                    spec = yaml.safe_load(config.read_text())
                    if name != 'scenarios':
                        self.assertEqual((config.parent / spec['approaches_config']).resolve(), REGISTRY)

    def test_default_controller(self):
        cfg = yaml.safe_load((ROOT / 'olympus/configs/training/config.yaml').read_text())
        self.assertEqual(cfg['runtime'], {
            'algorithm': 'ma_dreamer', 'state': 'astraea',
            'action': 'astraea', 'reward': 'sage',
        })
        orchestrator._activate_runtime_blocks(cfg)
        self.assertEqual(orchestrator._algorithm_implementation(cfg), 'ma_dreamer')
        self.assertEqual(registry.action_module('astraea').apply_cwnd(200, 1., 4, 1000), 205)
        reward = registry.reward_module('sage').RewardCalc(initial_bw_bytes_s=1000.)
        self.assertAlmostEqual(reward.step({'avg_thr': 500, 'avg_urtt': 20, 'min_rtt': 10}), 3.125)

    def test_scheduled_flow_can_be_starved(self):
        from olympus.common.flow_schedule import FlowSchedule
        from olympus.rewards.astraea import RewardCalc

        schedule = FlowSchedule(0, [0., 2.], [10., 4.], 1)
        calc = RewardCalc(flow_start_delays=[0., 2.], flow_durations=[10., 4.], agent_id=1)
        for seconds, active, count in [(1, False, 1), (3, True, 2), (7, False, 1)]:
            raw = {'time_s': seconds, 'avg_thr': 0.}
            self.assertEqual(schedule.membership(raw), (active, count))
            calc.step(raw)
            self.assertEqual(calc.last_components['flow_present'], active)
            self.assertEqual(calc.last_components['active_flows'], count)

    def test_paper_models_are_grouped_and_resolve(self):
        models = {'sac', 'dreamer_v3', 'orca', 'ma_td3'}
        self.assertEqual(registry.PAPER_MODELS, models)
        for name in models:
            with self.subTest(model=name):
                package = registry.algorithm_module(name)
                self.assertIn('paper_models', Path(package.__file__).parts)
                self.assertTrue(Path(registry.learner_script(name)).is_file())
                self.assertTrue(Path(registry.worker_script(name)).is_file())
