"""Domain-independent tests of the optional predictive world-model objective."""
import copy
import unittest
from unittest import mock

import numpy as np
import torch

from olympus.common.world_prediction import WorldPredictionObjective
from olympus.algorithms.ma_dreamer.model import LocalWorldModel, GlobalWorldModel

torch.set_num_threads(1)


class WorldPredictionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.local=LocalWorldModel(state_dim=3,hidden=16,embed_dim=8,h_dim=16,
                                   latent_groups=2,latent_classes=4,reward_bins=15)
        self.glob=GlobalWorldModel(max_agents=2,state_dim=3,hidden=16,embed_dim=8,h_dim=16,
                                  latent_groups=2,latent_classes=4,local_h_dim=16,
                                  local_latent_groups=2,local_latent_classes=4,reward_bins=15)
        self.options=dict(enabled=True,batch_size=2,warmup=2,horizons=[1,3])
        self.states=torch.randn(2,7,2,3)
        self.actions=torch.randn(2,7,2,1)*.1
        self.local_reward=self.states[...,0].clone()
        self.team_reward=self.local_reward.sum(-1)
        self.dones=torch.zeros(2,7)
        self.mask=torch.ones(2,7,2)

    def compute(self, options=None, states=None, team=None):
        objective=WorldPredictionObjective(options or self.options,seq_len=7)
        torch.manual_seed(73)
        return objective.losses(self.local,self.glob,
            self.states if states is None else states,self.actions,self.local_reward,
            self.team_reward if team is None else team,self.dones,self.mask)

    def test_prediction_loss_trains_prior_dynamics_decoder_and_reward(self):
        local,glob,metrics=self.compute()
        (local+glob).backward()
        self.assertGreater(metrics['wm_train_global_n'],0)
        for world in [self.local,self.glob]:
            for component in [world.rssm.gru,world.rssm.prior_net,world.decoder,world.reward_head]:
                grads=[p.grad for p in component.parameters() if p.grad is not None]
                self.assertTrue(grads)
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(g.abs().sum().item() for g in grads),0)
            # Full-state observed reconstruction trains the encoder as well.
            self.assertGreater(sum(p.grad.abs().sum().item() for p in world.encoder.parameters()
                                   if p.grad is not None),0)

    def test_latent_targets_do_not_train_the_future_observation_encoder(self):
        options=dict(self.options,posterior_weight=0.)
        local,glob,_=self.compute(options)
        (local+glob).backward()
        for world in [self.local,self.glob]:
            self.assertTrue(all(p.grad is None or not bool(p.grad.any())
                                for p in world.encoder.parameters()))

    def test_future_observation_cannot_correct_an_open_loop_prediction(self):
        options=dict(self.options,horizons=[3],posterior_weight=0.,reward_weight=0.,latent_weight=0.)
        before=self.compute(options)
        corrupted=self.states.clone();corrupted[:,2]+=100
        after=self.compute(options,states=corrupted)
        torch.testing.assert_close(before[0],after[0],rtol=0,atol=0)
        torch.testing.assert_close(before[1],after[1],rtol=0,atol=0)

    def test_missing_ticks_and_terminals_invalidate_later_targets(self):
        for boundary in ['gap','terminal']:
            with self.subTest(boundary=boundary):
                self.mask.fill_(1);self.dones.zero_()
                if boundary=='gap':self.mask[:,3]=0
                else:self.dones[:,3]=1
                before=self.compute()
                corrupted=self.states.clone();corrupted[:,4:]=10000
                after=self.compute(states=corrupted)
                torch.testing.assert_close(before[0],after[0],rtol=0,atol=0)
                torch.testing.assert_close(before[1],after[1],rtol=0,atol=0)
                self.assertEqual(float(before[2]['wm_train_global_n']),2.)

    def test_inactive_observation_padding_is_ignored(self):
        self.mask[:,:,1]=0
        before=self.compute()
        corrupted=self.states.clone();corrupted[:,:,1]=10000
        after=self.compute(states=corrupted)
        torch.testing.assert_close(before[0],after[0],rtol=0,atol=0)
        torch.testing.assert_close(before[1],after[1],rtol=0,atol=0)

    def test_no_eligible_sequences_produces_finite_zero(self):
        self.mask[:,0]=0
        local,glob,metrics=self.compute()
        self.assertEqual(float(local+glob),0.)
        self.assertEqual(float(metrics['wm_train_global_n']),0.)
        (local+glob).backward()

    def test_multi_output_rewards_are_supported(self):
        self.glob=GlobalWorldModel(max_agents=2,state_dim=3,hidden=16,embed_dim=8,h_dim=16,
            latent_groups=2,latent_classes=4,local_h_dim=16,local_latent_groups=2,
            local_latent_classes=4,reward_bins=15)
        local,glob,_=self.compute(team=self.local_reward)
        self.assertTrue(torch.isfinite(local+glob))
        (local+glob).backward()

    def test_legacy_checkpoint_and_changed_objective_are_distinguished(self):
        disabled=WorldPredictionObjective()
        enabled=WorldPredictionObjective(self.options)
        self.assertEqual(disabled.columns,[])
        disabled.assert_checkpoint_compatible({})
        enabled.assert_checkpoint_compatible({'world_prediction_objective':enabled.metadata()})
        for current,checkpoint in [(enabled,{}),(disabled,{'world_prediction_objective':enabled.metadata()})]:
            with self.assertRaisesRegex(ValueError,'different world-model'):
                current.assert_checkpoint_compatible(checkpoint)
        with self.assertRaisesRegex(ValueError,'must fit'):
            WorldPredictionObjective(self.options,seq_len=4)

    def test_real_learner_runs_an_update_and_logs_the_objective(self):
        import csv
        import tempfile
        from pathlib import Path
        from olympus.algorithms.ma_dreamer import learner as module
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(torch.cuda,'is_available',return_value=False):
            cfg=dict(training=dict(batch_size=2,seq_len=7,min_replay=1,horizon=2,
                                   checkpoint=str(Path(directory)/'model.pt'),log_path=str(Path(directory)/'metrics.csv'),
                                   world_prediction=self.options,prediction_log_every=0,
                                   reward_bins=15,value_bins=15,actor_warmup_steps=0),
                     agent=dict(hidden=16,embed_dim=8,h_dim=16,latent_groups=2,latent_classes=4,
                                global_hidden=16,global_embed_dim=8,global_h_dim=16,
                                global_latent_groups=2,global_latent_classes=4,max_agents=2))
            learner=module.Learner(cfg,0,b'test',start_manager=False)
            for i in range(20):
                for agent in [0,1]:
                    s=np.full(module.STATE_DIM,.1*i,np.float32)
                    learner.buf.push(module.Experience(s,.1,.2,s,10.,agent,'toy',i,False,f'a{agent}',i))
            try:self.assertTrue(learner._update())
            finally:learner.stop()
            with open(Path(directory)/'metrics.csv') as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),1)
            self.assertGreater(float(rows[0]['wm_train_global_n']),0)
            self.assertTrue(np.isfinite(float(rows[0]['wm_train_global_loss'])))
            checkpoint=torch.load(Path(directory)/'model.pt',weights_only=False)
            self.assertEqual(checkpoint['world_prediction_objective'],
                             WorldPredictionObjective(self.options).metadata())
            restored=module.Learner(cfg,0,b'test',start_manager=False)
            restored.stop()
            changed=copy.deepcopy(cfg)
            changed['training']['world_prediction']['enabled']=False
            with self.assertRaisesRegex(ValueError,'different world-model'):
                module.Learner(changed,0,b'test',start_manager=False)


if __name__=='__main__':unittest.main()
