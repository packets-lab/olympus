"""Load a checkpoint's world models behind one forecasting interface.

MA-Dreamer exposes a *joint* model (``filter``/``repeat``/``step``/
``decode``/``reward``) and a *local* one (``filter``/``repeat``/``step``/
``decode``). States are opaque tuples. ``decode`` returns the decoder mean
in symlog observation space, the space the reconstruction losses use. The model module must be imported in a process whose
``SAO_STATE`` / ``SAO_ACTION_*`` match the run (see ``runs.child_env``).
"""

from __future__ import annotations

import importlib
import inspect

import torch


def section(cfg: dict, key: str) -> dict:
    """The learner's ``training``/``agent`` block (top level of the resolved
    config, else the algorithm's own block)."""
    if isinstance(cfg.get(key), dict):
        return cfg[key]
    algorithm = (cfg.get('runtime') or {}).get('algorithm', '')
    return ((cfg.get('algorithms') or {}).get(algorithm) or {}).get(key) or {}


def _build(cls, **kwargs):
    """Construct with the kwargs this revision of ``cls`` accepts."""
    accepted = inspect.signature(cls.__init__).parameters
    return cls(**{k: v for k, v in kwargs.items() if k in accepted})


def symlog(x):
    return x.sign() * x.abs().log1p()


def symexp(x):
    return x.sign() * (x.abs().exp() - 1.0)


def _repeat(state, k):
    return tuple(s.repeat(k, *([1] * (s.dim() - 1))) for s in state)


def _team(values, members):
    """``[B]`` team value from a shared ``[B]`` or per-agent ``[B, A]`` head."""
    if values.dim() == 1:
        return values
    weight = members.to(values.dtype)
    return (values * weight).sum(-1) / weight.sum(-1).clamp_min(1.0)


# ── flat: ma_dreamer ─────────────────────────────────────

class FlatJoint:
    """Concatenated joint observation + mask through one dreamer_v3 RSSM."""

    def __init__(self, world):
        self.world = world
        self.agents, self.dim = world.max_agents, world.state_dim

    def filter(self, x, a, m, g, start, context):
        world, n = self.world, x.shape[0]
        joint = torch.cat([x[:, :context].flatten(2), m[:, :context]], -1)
        embed = world.encoder(joint)
        h, z = world.rssm.initial(n, x.device)
        for t in range(context):
            keep = (t >= start).to(x.dtype).unsqueeze(-1)   # blank until flows exist
            h, z = h * keep, z * keep
            h, z, _, _ = world.rssm.step(h, z, a[:, t] * m[:, t], embed[:, t])
        return (h, z)

    repeat = staticmethod(_repeat)

    def step(self, state, action, members):
        return self.world.rssm.imagine_step(*state, action * members, sample=True)

    def decode(self, state):
        out = self.world.decoder(*state)[..., :self.agents * self.dim]
        return out.reshape(*out.shape[:-1], self.agents, self.dim)

    def reward(self, state, members):
        world = self.world
        value = symexp(world.twohot_reward.expectation(world.reward_head(*state)))
        return _team(value, members)


class FlatLocal:
    def __init__(self, world):
        self.world = world

    def filter(self, x, a, present, start, context):
        world, n = self.world, x.shape[0]
        embed = world.encoder(x[:, :context])
        h, z = world.rssm.initial(n, x.device)
        for t in range(context):
            keep = (t >= start).to(x.dtype).unsqueeze(-1)   # a worker starts blank
            h, z = h * keep, z * keep
            h, z, _, _ = world.rssm.step(h, z, a[:, t], embed[:, t])
        return (h, z)

    repeat = staticmethod(_repeat)

    def step(self, state, action):
        return self.world.rssm.imagine_step(*state, action, sample=True)

    def decode(self, state):
        return self.world.decoder(*state)


# ── loading ──────────────────────────────────────────────────────────────────

def _reward_dim(state_dict, bins):
    biases = [v for k, v in state_dict.items()
              if k.startswith('reward_head.') and k.endswith('bias')]
    return max(1, int(biases[-1].shape[0]) // int(bins)) if biases else 1


def load(cfg: dict, checkpoint: str, implementation: str, device='cpu'):
    """Return ``(joint, local, info)`` adapters for ``checkpoint``."""
    from olympus.common.registry import model_module
    module = model_module(implementation)
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    meta = ckpt.get('state_meta') or {}
    state_dim = int(meta.get('state_dim') or module.STATE_DIM)
    if state_dim != int(module.STATE_DIM):
        raise RuntimeError(
            f'checkpoint state_dim {state_dim} != {module.STATE_NAME} '
            f'STATE_DIM {module.STATE_DIM}; SAO_STATE does not match the run')
    max_agents = int(ckpt.get('max_agents') or 4)
    training, agent = section(cfg, 'training'), section(cfg, 'agent')
    action_dim = int(getattr(module, 'ACTION_DIM', 1))
    hidden = int(agent.get('hidden', 256))
    embed = int(agent.get('embed_dim', 128))
    h_dim = int(agent.get('h_dim', 256))
    groups = int(agent.get('latent_groups', 8))
    classes = int(agent.get('latent_classes', 8))
    reward = dict(reward_bins=int(training.get('reward_bins', 255)),
                  reward_low=float(training.get('value_low', -20.0)),
                  reward_high=float(training.get('value_high', 20.0)))
    local_kwargs = dict(state_dim=state_dim, action_dim=action_dim, hidden=hidden,
                        embed_dim=embed, h_dim=h_dim, latent_groups=groups,
                        latent_classes=classes, **reward)

    local_world = _build(module.LocalWorldModel, **local_kwargs)
    joint_world = _build(
        module.GlobalWorldModel, max_agents=max_agents, state_dim=state_dim,
        action_dim=action_dim,
        hidden=int(agent.get('global_hidden', hidden)),
        embed_dim=int(agent.get('global_embed_dim', embed)),
        h_dim=int(agent.get('global_h_dim', h_dim)),
        latent_groups=int(agent.get('global_latent_groups', groups)),
        latent_classes=int(agent.get('global_latent_classes', classes)),
        local_h_dim=h_dim, local_latent_groups=groups,
        local_latent_classes=classes,
        reward_dim=_reward_dim(ckpt['global_world_model'], reward['reward_bins']),
        **reward)
    wrap_joint, wrap_local = FlatJoint, FlatLocal

    local_world.load_state_dict(ckpt['local_world_model'])
    joint_world.load_state_dict(ckpt['global_world_model'])
    local_world.to(device).eval()
    joint_world.to(device).eval()
    info = dict(state_dim=state_dim, max_agents=max_agents,
                learner_step=int(ckpt.get('step', 0) or 0),
                imagination_horizon=int(training.get('horizon', 15)))
    return wrap_joint(joint_world), wrap_local(local_world), info
