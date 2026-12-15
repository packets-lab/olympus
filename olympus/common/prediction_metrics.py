"""Read-only, action-conditioned forecasts on MA-Dreamer's training replay.

These are pre-update replay diagnostics, not held-out validation. Observations
condition only the warmup prefix; the remaining steps use recorded actions and
the RSSM prior. Greedy categorical latents make the diagnostic deterministic
without consuming the training RNG. State errors use the decoder's symlog
space, while reward errors use the actual local/team reward units.
"""

import math

import torch


def _symlog(value):
    return value.sign() * value.abs().log1p()


class PredictionMetrics:
    def __init__(self, training):
        self.every = int(training.get('prediction_log_every', 100))
        self.warmup = int(training.get('prediction_warmup', 16))
        self.batch_size = int(training.get('prediction_batch_size', 8))
        self.horizons = tuple(sorted(set(int(h) for h in training.get(
            'prediction_horizons', [1, 5, 15]))))
        if self.every < 0 or self.every % 10:
            raise ValueError('prediction_log_every must be 0 or a multiple of 10')
        if self.warmup < 1 or self.batch_size < 1:
            raise ValueError('prediction warmup and batch size must be positive')
        if not self.horizons or self.horizons[0] < 1:
            raise ValueError('prediction_horizons must contain positive steps')
        self.columns = [
            f'pred_{world}_{metric}_h{horizon}'
            for world in ('local', 'global')
            for horizon in self.horizons
            for metric in ('state_rmse', 'persistence_rmse', 'reward_mae', 'n')
        ]

    def due(self, step):
        return self.every > 0 and step % self.every == 0

    def empty(self):
        return {key: (0 if '_n_h' in key else math.nan)
                for key in self.columns}

    @torch.no_grad()
    def measure(self, local_world, global_world, states, actions,
                local_rewards, team_rewards, dones, agent_mask):
        """Accept the learner's [batch, time, agent, ...] aligned tensors."""
        result = self.empty()
        states = states[:self.batch_size]
        actions = actions[:self.batch_size]
        local_rewards = local_rewards[:self.batch_size]
        team_rewards = team_rewards[:self.batch_size]
        dones = dones[:self.batch_size]
        agent_mask = agent_mask[:self.batch_size]
        batch, length, agents, features = states.shape
        if length <= self.warmup:
            return result

        # A missing tick or join/leave invalidates the rest of this window.
        # Shorter horizons before the event remain usable. An entirely absent
        # agent is padding; a present agent with zero throughput is still scored.
        present = agent_mask > 0
        stable = (present == present[:, :1]).all(dim=-1)
        valid = (stable & present.any(dim=-1) & (dones < 0.5))
        valid = valid.long().cumprod(dim=1).bool()
        initial_mask = present[:, 0].float()

        def flatten_flows(value):
            return value.transpose(1, 2).reshape(
                batch * agents, length, *value.shape[3:])

        # Restore all training/evaluation flags, including mixed submodule modes.
        modes = {module: module.training for world in (local_world, global_world)
                 for module in world.modules()}
        local_world.eval()
        global_world.eval()
        try:
            local_valid = (valid[:, None, :] & present.transpose(1, 2))
            self._forecast(
                result, 'local', local_world, flatten_flows(states),
                flatten_flows(actions), flatten_flows(states),
                flatten_flows(local_rewards),
                local_valid.reshape(batch * agents, length),
                states.new_ones(batch * agents, features),
                states.new_ones(batch * agents),
            )
            joint_states = global_world.pack_joint_state(states, agent_mask)
            reward_mask = (initial_mask if team_rewards.ndim == 3
                           else states.new_ones(batch))
            self._forecast(
                result, 'global', global_world, joint_states,
                actions.squeeze(-1) * agent_mask,
                states.reshape(batch, length, agents * features), team_rewards,
                valid, initial_mask.repeat_interleave(features, dim=-1),
                reward_mask,
            )
        finally:
            for module, mode in modes.items():
                module.training = mode
        return result

    def _forecast(self, result, name, world, inputs, actions, targets, rewards,
                  valid, feature_mask, reward_mask):
        horizons = [h for h in self.horizons if self.warmup + h <= inputs.shape[1]]
        if not horizons:
            return
        # Filter before model inference: no work on unusable replay rows.
        keep = valid[:, self.warmup]
        if not keep.any():
            return
        inputs, actions = inputs[keep], actions[keep]
        targets, rewards, valid = targets[keep], rewards[keep], valid[keep]
        feature_mask, reward_mask = feature_mask[keep], reward_mask[keep]
        h, z = world.rssm.initial(inputs.shape[0], inputs.device)
        embeds = world.encoder(inputs[:, :self.warmup])
        for t in range(self.warmup):
            # Replay action[t] produced observation[t] (the next_state field).
            h, z, _, _ = world.rssm.step(
                h, z, actions[:, t], embeds[:, t], sample=False)
        baseline = _symlog(targets[:, self.warmup - 1])
        for horizon in range(1, max(horizons) + 1):
            t = self.warmup + horizon - 1
            h, z = world.rssm.imagine_step(h, z, actions[:, t], sample=False)
            if horizon not in horizons:
                continue
            eligible = valid[:, t]
            count = int(eligible.sum().item())
            prefix = f'pred_{name}_'
            result[f'{prefix}n_h{horizon}'] = count
            if not count:
                continue
            # Global decoder appends membership channels: score only the real
            # state features and exclude inactive agents, not their zero padding.
            prediction = world.decoder(h, z)[eligible, :targets.shape[-1]]
            target = _symlog(targets[eligible, t])
            weights = feature_mask[eligible]
            denominator = weights.sum().clamp_min(1.0)
            error = ((prediction - target).square() * weights).sum()
            persistence = ((baseline[eligible] - target).square() * weights).sum()
            result[f'{prefix}state_rmse_h{horizon}'] = float(
                (error / denominator).sqrt().item())
            result[f'{prefix}persistence_rmse_h{horizon}'] = float(
                (persistence / denominator).sqrt().item())
            logits = world.reward_head(h[eligible], z[eligible])
            prediction_symlog = world.twohot_reward.expectation(logits)
            reward_prediction = (prediction_symlog.sign()
                                 * prediction_symlog.abs().expm1())
            weights = reward_mask[eligible]
            reward_error = (reward_prediction - rewards[eligible, t]).abs()
            result[f'{prefix}reward_mae_h{horizon}'] = float(
                ((reward_error * weights).sum()
                 / weights.sum().clamp_min(1.0)).item())
