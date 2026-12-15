"""Optional domain-independent multi-step training for categorical world models.

The posterior objective learns from observed sequences; this objective additionally
trains observation/reward predictions made by the prior without future observations.
All targets are existing observations, rewards and detached posterior distributions.
"""
import math

import torch
import torch.nn.functional as F


class WorldPredictionCompatibilityError(ValueError):
    pass


def symlog(value):
    return value.sign() * value.abs().log1p()


def masked_mean(value, mask):
    mask = mask.to(value)
    return torch.where(mask > 0, value * mask, torch.zeros_like(value)).sum() / mask.sum().clamp_min(1.)


class WorldPredictionObjective:
    VERSION = 'observed_and_open_loop_full_state_reward_v1'
    METRICS = ('loss', 'posterior_state', 'future_state', 'future_reward', 'future_latent', 'n')

    def __init__(self, options=None, seq_len=None):
        options = dict(options or {})
        defaults = dict(enabled=False, batch_size=8, warmup=16,
                        horizons=[1, 5, 15], posterior_weight=1.,
                        state_weight=1., reward_weight=1., latent_weight=.1,
                        state_reduction='sum')
        unknown = set(options) - set(defaults)
        if unknown:
            raise ValueError('unknown world_prediction option(s): ' + ', '.join(sorted(unknown)))
        defaults.update(options)
        self.options = defaults
        self.enabled = bool(defaults['enabled'])
        defaults['enabled'] = self.enabled
        for key in ('batch_size', 'warmup'):
            value = defaults[key]
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError('world_prediction ' + key + ' must be a positive integer')
            defaults[key] = int(value)
        horizons = defaults['horizons']
        if (not isinstance(horizons, (list, tuple)) or not horizons
                or any(isinstance(h, bool) or int(h) != h or h < 1 for h in horizons)):
            raise ValueError('world_prediction horizons must be positive integers')
        defaults['horizons'] = sorted(set(int(h) for h in horizons))
        if defaults['state_reduction'] not in ('sum', 'mean'):
            raise ValueError('world_prediction state_reduction must be sum or mean')
        for key in ('posterior_weight', 'state_weight', 'reward_weight', 'latent_weight'):
            weight = float(defaults[key])
            if not math.isfinite(weight) or weight < 0:
                raise ValueError('world_prediction ' + key + ' must be finite and nonnegative')
            defaults[key] = weight
        if self.enabled and seq_len is not None:
            if defaults['warmup'] + defaults['horizons'][-1] > seq_len:
                raise ValueError('world_prediction warmup + max(horizons) must fit seq_len')

    @property
    def columns(self):
        return ([f'wm_train_{world}_{metric}' for world in ('local', 'global') for metric in self.METRICS]
                if self.enabled else [])

    def metadata(self):
        return dict(version=self.VERSION, **self.options) if self.enabled else None

    def assert_checkpoint_compatible(self, checkpoint):
        if checkpoint.get('world_prediction_objective') != self.metadata():
            raise WorldPredictionCompatibilityError(
                'checkpoint uses a different world-model prediction objective; start a fresh run')

    def _zero(self, world):
        zero = next(world.parameters()).sum() * 0.
        return zero, {key: zero.detach() for key in self.METRICS}

    def _state_loss(self, squared_error, weights):
        # Treat the complete observation as one event: sum feature errors,
        # then average examples. Padding does not create extra easy targets.
        per_example = torch.where(weights > 0, squared_error * weights,
                                  torch.zeros_like(squared_error)).sum(-1)
        count = weights.sum(-1)
        if self.options['state_reduction'] == 'mean':
            per_example = per_example / count.clamp_min(1.)
        return masked_mean(per_example, count > 0)

    def loss(self, world, inputs, actions, rewards, valid, feature_mask, reward_mask):
        """Train a world model from [batch,time,...] tensors.

        valid is cumulative within the sampled prefix/window: a missing tick,
        membership change or terminal boundary invalidates all later targets.
        Recorded actions[t] produced observation[t]. Future observations are
        used only for detached target posteriors and reconstruction targets.
        """
        options = self.options
        warmup, horizons = options['warmup'], options['horizons']
        length = warmup + horizons[-1]
        if inputs.shape[1] < length:
            raise ValueError('world_prediction sequence is shorter than the configured forecast')
        valid = valid[:, :length].bool().long().cumprod(1).bool()
        keep = valid[:, warmup]
        if not bool(keep.any()):
            return self._zero(world)
        inputs, actions, rewards = inputs[keep, :length], actions[keep, :length], rewards[keep, :length]
        valid = valid[keep]
        feature_mask = feature_mask[keep, :length]
        reward_mask = reward_mask[keep, :length]
        # Burn-in initializes the rollout without backpropagating through its
        # whole prefix. The observed branch also trains full-state decoding;
        # only the latent consistency target is detached.
        with torch.no_grad():
            prefix_embeds = world.encoder(inputs[:, :warmup])
            h, z = world.rssm.initial(inputs.shape[0], inputs.device)
            for t in range(warmup):
                h, z, _, _ = world.rssm.step(h, z, actions[:, t], prefix_embeds[:, t])
        future_embeds = world.encoder(inputs[:, warmup:length])
        observed_h, observed_z = h, z
        targets = []
        for t in range(warmup, length):
            observed_h, observed_z, _, post = world.rssm.step(
                observed_h, observed_z, actions[:, t], future_embeds[:, t-warmup])
            targets.append((observed_h, observed_z, post.detach()))
        posterior_losses, state_losses, reward_losses, latent_losses = [], [], [], []
        counts = []
        for step in range(1, horizons[-1] + 1):
            t = warmup + step - 1
            # This branch never receives future observations or posteriors.
            h, z = world.rssm.imagine_step(h, z, actions[:, t])
            if step not in horizons:
                continue
            observed_h, observed_z, post = targets[step - 1]
            feature_weights = feature_mask[:, t] * valid[:, t, None]
            target = symlog(inputs[:, t])
            posterior_losses.append(self._state_loss(
                (world.decoder(observed_h, observed_z) - target).square(), feature_weights))
            state_losses.append(self._state_loss(
                (world.decoder(h, z) - target).square(), feature_weights))
            reward_logits = world.reward_head(h, z)
            encoded_reward = world.twohot_reward.encode(symlog(rewards[:, t]))
            reward_per = -(encoded_reward * F.log_softmax(reward_logits, -1)).sum(-1)
            rw = reward_mask[:, t]
            rv = valid[:, t]
            while rv.ndim < rw.ndim:
                rv = rv.unsqueeze(-1)
            reward_losses.append(masked_mean(reward_per, rw * rv))
            # KL(detached observed posterior || multi-step prior); the prior is
            # trained through its entire action-conditioned rollout.
            prior = world.rssm.prior_net(h).reshape_as(post)
            kl = F.kl_div(F.log_softmax(prior, -1), F.softmax(post, -1), reduction='none').sum(-1).mean(-1)
            latent_losses.append(masked_mean(kl, valid[:, t]))
            counts.append(valid[:, t].sum())
        posterior = torch.stack(posterior_losses).mean()
        state = torch.stack(state_losses).mean()
        reward = torch.stack(reward_losses).mean()
        latent = torch.stack(latent_losses).mean()
        loss = (options['posterior_weight'] * posterior + options['state_weight'] * state
                + options['reward_weight'] * reward + options['latent_weight'] * latent)
        metrics = dict(loss=loss.detach(), posterior_state=posterior.detach(),
                       future_state=state.detach(), future_reward=reward.detach(),
                       future_latent=latent.detach(), n=torch.stack(counts).sum().detach())
        return loss, metrics

    def losses(self, local_world, global_world, states, actions, local_rewards,
               team_rewards, dones, agent_mask):
        """Adapt the generic objective to local and masked joint observations."""
        count = self.options['batch_size']
        states, actions = states[:count], actions[:count]
        local_rewards, team_rewards = local_rewards[:count], team_rewards[:count]
        dones, agent_mask = dones[:count], agent_mask[:count]
        batch, length, agents, features = states.shape
        present = agent_mask > 0
        stable = (present == present[:, :1]).all(-1)
        valid = stable & present.any(-1) & (dones < .5)
        # Inactive values must have no influence, even in diagnostic/adversarial
        # input tensors with nonzero padding.
        clean = torch.where(present[..., None], states, torch.zeros_like(states))
        joint = global_world.pack_joint_state(clean, agent_mask)
        joint_features = torch.cat([
            agent_mask.repeat_interleave(features, -1), torch.ones_like(agent_mask)], -1)
        joint_reward_mask = (agent_mask if team_rewards.ndim == 3
                             else states.new_ones(batch, length))
        global_loss, global_metrics = self.loss(
            global_world, joint, actions.squeeze(-1) * agent_mask, team_rewards,
            valid, joint_features, joint_reward_mask)
        def flatten(value):
            return value.transpose(1, 2).reshape(batch * agents, length, *value.shape[3:])
        local_valid = (valid[:, None, :] & present.transpose(1, 2)).reshape(batch*agents, length)
        local_loss, local_metrics = self.loss(
            local_world, flatten(clean), flatten(actions), flatten(local_rewards),
            local_valid, states.new_ones(batch*agents, length, features),
            states.new_ones(batch*agents, length))
        metrics = {f'wm_train_{kind}_{name}': value
                   for kind, data in [('local', local_metrics), ('global', global_metrics)]
                   for name, value in data.items()}
        return local_loss, global_loss, metrics
