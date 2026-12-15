# MA-Dreamer

MA-Dreamer is [`dreamer_v3`](../paper_models/dreamer_v3) extended to jointly train several
congestion-control flows that share one episode, using a training-only global
world model to produce a *shared* imagined rollout for every agent. It is a
multi-agent, CTDE (centralized-training, decentralized-execution) world-model
algorithm: `MULTI_AGENT = True` in [`__init__.py`](__init__.py), one worker
process per flow, one learner shared by the whole episode.

This document assumes familiarity with `dreamer_v3` (categorical RSSM,
symlog/twohot heads, imagined lambda-returns — see
[`dreamer_v3/model.py`](../paper_models/dreamer_v3/model.py)) and describes only what
changes to make it multi-agent. [`../README.md`](../README.md) covers the
generic learner/model/worker architecture both packages follow.

## Why not just run N independent DreamerV3 agents?

Independent per-flow world models can each only see their own
observation, so none of them can imagine how the *other* flows in the episode
will react to a candidate action — a fairness or shared-bottleneck reward
depends on joint behavior. MA-Dreamer keeps per-flow execution (each worker
still only sees its own state) but adds a second, joint world model that is
used purely as a training-time simulator: it imagines all agents' future
states together, one consistent trajectory at a time, so the actor and critic
are trained against multi-agent dynamics instead of single-agent ones.

## Two world models

| | `LocalWorldModel` | `GlobalWorldModel` |
| --- | --- | --- |
| Input | one flow's `STATE_DIM` observation | all flows' observations + presence mask, concatenated (`joint_state_dim = max_agents * STATE_DIM + max_agents`) |
| Action | that flow's own action | all flows' actions, masked |
| Used by | worker (execution) *and* learner (training) | learner only |
| RSSM latent | `latent_groups × latent_classes`, per flow | its own, separate, usually larger `global_latent_groups × global_latent_classes` |
| Extra heads | encoder/decoder/reward/continue (same as `dreamer_v3.WorldModel`) | same, plus `agent_h_head` / `agent_z_head` (`GlobalWorldModel.agent_latents`) that decode each agent's *local* `(h, z)` out of the joint latent |
| Reward head | scalar per-flow reward | one bounded credit reward per agent |

Both are defined in [`model.py`](model.py) and reuse the exact same
`Encoder`, `Decoder`, `RSSM`, `RewardHead`, `ContinueHead`, `TwoHot`,
`kl_categorical`, and `lambda_return` building blocks from
[`dreamer_v3/model.py`](../paper_models/dreamer_v3/model.py) — nothing about the core
world-model math changes, only what it's built on top of.

Only one `Actor` and one `Critic` exist (parameter-shared across flows, same
classes as `dreamer_v3`), because the congestion-control agents are
homogeneous. They always operate on a *local* `(h, z)` pair — either the real
`LocalWorldModel` posterior (at execution time) or a local latent
*translated out of* the global imagined trajectory by `agent_latents`
(during training).

## The global→local translation

This is the piece with no `dreamer_v3` analogue. `GlobalWorldModel` doesn't
just imagine a joint state — it also has to hand the shared actor/critic
something in the same latent space the real per-flow `LocalWorldModel`
produces, since that's the only latent space they were trained against.

`GlobalWorldModel.agent_latents(h, z)` runs `agent_h_head` / `agent_z_head`
(MLPs from the joint feature `[h, z]`) to regress `max_agents` local
`(h_i, z_i)` pairs out of one joint state. During the world-model update,
these heads are trained with an auxiliary loss (`agent_h_loss`,
`agent_z_loss` in `GlobalWorldModel.loss`) against the *real*
`LocalWorldModel` posteriors computed for the same batch — masked so an
inactive agent slot contributes nothing. `latent_h_weight` /
`latent_z_weight` control this term.

At imagination time the flow is:

```text
global (h, z)  →  agent_latents()  →  per-agent local (h_i, z_i)
                                            |
                                            v
                                   shared Actor(h_i, z_i) → a_i
                                            |
                                  a stacked across agents, masked
                                            v
                            GlobalWorldModel.rssm.imagine_step(h, z, a) → next (h, z)
```

So the actor is always evaluated on something shaped like a local latent
(same input contract as the worker's live policy), but the trajectory that
latent came from was rolled out jointly.

## Replay: aligning independently-running workers

`dreamer_v3`'s `ReplayBuffer` samples one flow's own trajectory chunks.
MA-Dreamer's `JointReplayBuffer` (in [`learner.py`](learner.py)) instead has
to reconstruct *simultaneous* joint timesteps out of `max_agents` workers
that each tick independently and push in their own batches. Each
`Experience` (see below) carries `group_id` (which episode slot) and
`group_step` (an aligned tick index within that slot, computed by
`flow_backend.episode_step` and paced with `flow_backend.wait_collection_step`
so co-active flows sample in phase — see `worker.py`). The buffer indexes by
`(group_id, agent_id, group_step)` and `sample_chunks` fills a
`(seq_len, max_agents, ...)` array per sampled group, zero-filling any
agent/step combination nobody has reported (that's what `mask` records).

`Experience` also differs from `dreamer_v3.Experience` by adding
`avg_throughput` (needed for the fairness term below), `agent_id`, `group_id`,
and `group_step`.

### Mask semantics

`mask[t, agent_id] = 1` means agent `agent_id` was scheduled present in the
episode at joint tick `t` and pushed an experience for it — not merely that it
had positive throughput. A starved flow (still scheduled, zero throughput)
keeps pushing so the learner's fairness term can see the starvation; only a
flow the environment's join/leave schedule has actually dropped stops
contributing to the mask (see `worker.py`'s `flow_present` handling, and
`project_memory: MARL mask = scheduled membership only`). Benchmarks and
evaluation must dispatch multi-agent checkpoints through
`run_episode_auto`, not `run_episode`, to respect this.

## Per-agent credit reward

Local rewards are combined into bounded per-agent targets via
[`olympus/common/marl_team_reward.py`](../../common/marl_team_reward.py). For
active flow `i`:

`base_i = credit_local_weight * local_i + (1 - credit_local_weight) * mean(local)`

`reward_i = base_i * fairness_keep * over_share_keep_i`

`R_fair` is throughput CV (0 = perfectly fair), independent of the number of
active flows. The second discount applies only to flows above the active-flow
mean, with excess normalized by that mean (the fair share). Both
discounts retain at least `min_reward_fraction`, so rewards remain
non-negative. The settings are `reward.fairness_weight`,
`reward.min_reward_fraction`, `reward.credit_local_weight`, and
`reward.credit_over_share_weight`; removed legacy credit and penalty-mode keys
are rejected at startup. Checkpoints record
`team_reward_formula: ma_dreamer_bounded_per_agent_credit_cv_v2`; checkpoints
without that marker are not resumed because their reward head and critic were
trained against a different objective.

## Imagination and the actor/critic update

Structurally the same three phases as `dreamer_v3.Learner._update` (world
model → imagine H steps → critic then actor), but every step is batched over
`max_agents` simultaneously instead of one flow:

1. **World-model step**: `LocalWorldModel.loss` trains on every
   `(batch_size * n_agents, seq_len, ...)` real transition (masked, so
   inactive agent-steps contribute nothing); `GlobalWorldModel.loss` trains on
   the same batch in joint form, plus the latent-translation losses above.
2. **Imagination**: starts from every valid joint posterior step
   (`row_mask = agent_mask.sum(-1) > 0`), then for `horizon` steps: translate
   to local latents (`agent_latents`), sample an action per agent from the
   *shared* actor, mask it into a joint action, and advance the
   *global* RSSM prior (`imagine_step`) — one joint imagined trajectory per
   start state, not one per agent.
3. **Critic**: same twohot/symlog/EMA-target machinery as `dreamer_v3`, but
   evaluated at every agent's translated local latent and masked by
   `imagine_mask` (which agents were part of that imagined trajectory).
4. **Actor**: same score-function objective (`log_prob * advantage`) plus
   entropy and action L2/smoothness regularizers, again reduced only over
   `imagine_mask`-valid agent-steps. One shared actor is updated from every
   agent's imagined experience at once — this is the parameter sharing that
   makes homogeneous multi-agent training tractable.

## Prediction diagnostics

`ma_dreamer` appends prediction diagnostics to
`telemetry/learner_metrics.csv`. They evaluate a small subset of the sampled
replay batch **before that update trains on it**. These are training-replay
diagnostics, not held-out generalization metrics.

The model first observes a real prefix, then predicts forward using only the
recorded actions and its prior. It receives no future observations during the
forecast. Greedy categorical latents make the measurement deterministic and
avoid consuming the training RNG; gradients, weights and optimizer state are
untouched. This is a point-forecast diagnostic, not uncertainty calibration of
the stochastic imagination distribution.

For each model (`local`, `global`) and horizon (`1`, `5`, `15` by default):

| CSV column pattern | Meaning |
| --- | --- |
| `pred_global_state_rmse_h15` | RMSE of 15-step-ahead state predictions in the decoder's **symlog observation space**; lower is better |
| `pred_global_persistence_rmse_h15` | Same error if every state feature stayed at its last observed value |
| `pred_global_reward_mae_h15` | Mean absolute error in actual reward units; global targets use the learner's shared or per-agent fairness/credit reward |
| `pred_global_n_h15` | Number of eligible joint sequences contributing to the metrics |
| `pred_local_*` | Corresponding local-model metrics; `n` counts individual flow sequences and reward targets are worker-local rewards |

State scoring excludes inactive agents and the global model's appended
membership channels. Present flows with zero throughput are included. Windows
must retain the same observed active-agent mask throughout the warmup and
forecast and must not cross a terminal marker. Missing ticks, joins and leaves
therefore invalidate the affected and later horizons. The mask comes from
replay availability; this does not establish that all scheduled flows were
successfully collected. These metrics primarily assess stable-membership
segments, not join/leave prediction accuracy.

Options live under `algorithms.ma_dreamer.training` (or `training` in a resolved
configuration):

```yaml
prediction_log_every: 100       # updates; 0 disables, otherwise multiple of 10
prediction_warmup: 16           # real observations before each forecast
prediction_batch_size: 8       # maximum sampled joint sequences evaluated
prediction_horizons: [1, 5, 15] # steps ahead, not milliseconds
```

At a nominal 20 ms tick the default horizons are 20, 100 and 300 ms, with
320 ms of warmup. To inspect 50-step (one-second) prediction, add `50` and use
`seq_len >= prediction_warmup + 50` (for example `seq_len: 128`). Unsupported
horizons or windows with no eligible sequences produce `NaN` errors and zero
counts. Between measurement updates the errors are also `NaN`, rather than
repeating stale values. The existing automatic learner-metric plots include
these columns and skip missing error samples.

Compare prediction RMSE against persistence at the same horizon, and inspect
reward MAE alongside state error. None of these values is a percentage
accuracy. Small state reconstruction loss alone does not establish forecasting
accuracy. Changing state representation changes the averaged feature space, so
compare checkpoints using the same state layout.

When resuming into a log with an older header, the learner preserves that CSV
as `*.pre_prediction_metrics` (with a numeric suffix if necessary) and creates
a fresh log with the new columns.

## Execution: what a worker actually runs

A worker (`worker.py`) never touches `GlobalWorldModel` — it only loads
`LocalWorldModel` + the shared `Actor` (checkpoint keys `local_world_model` /
`actor`), identical in shape to what a `dreamer_v3` worker loads. Its control
loop is the same fixed-cadence read-state → encode → RSSM step → act →
apply-CWND → push-experience loop as `dreamer_v3/worker.py`, with these
additions specific to multi-agent episodes:

- `agent_id`, `group_id`, `group_step` are resolved from
  `SAO_AGENT_ID`/`SAO_CPORT_BASE` and `flow_backend.episode_step`, and
  attached to every pushed `Experience`.
- `flow_present` (from the reward plugin's components) overrides the
  dead-flow heuristic for whether to keep pushing experiences — see mask
  semantics above.
- `avg_throughput` is pushed alongside the reward so the learner can compute
  `R_fair` without re-deriving it per worker.

`build_policy` in `model.py` constructs exactly this pair
(`LocalWorldModel` + `Actor`) for the standalone-policy contract in
`olympus/common/policy.py`.

## Summary of every difference from `dreamer_v3`

| Aspect | `dreamer_v3` | `ma_dreamer` |
| --- | --- | --- |
| `MULTI_AGENT` | `False` | `True` |
| World models | one (`WorldModel`) | two (`LocalWorldModel`, training-only `GlobalWorldModel`) |
| Replay buffer | per-trajectory chunks (`ReplayBuffer`) | per-`(group_id, agent_id, group_step)` joint chunks (`JointReplayBuffer`) |
| `Experience` fields | `state, action, reward, next_state, done, traj_id, step_in_traj` | adds `avg_throughput, agent_id, group_id, group_step` |
| Reward trained against | the flow's own per-flow reward | bounded per-agent credit reward (`marl_team_reward.py`) |
| Imagination | one trajectory per posterior step, one agent | one *joint* trajectory per posterior step, all agents advance together via the global RSSM |
| Actor/critic input | `LocalWorldModel`/`WorldModel`'s own `(h, z)` | local `(h, z)` *translated* from the global imagined latent (`agent_latents`) |
| Extra losses | recon, reward, continue, KL | same, plus `agent_h_loss`/`agent_z_loss` (global→local latent regression) |
| Checkpoint keys | `world_model`, `actor`, `critic` | `local_world_model`, `global_world_model`, `actor`, `critic`, plus `max_agents`, `team_reward_formula`, `fairness_metric`, and credit settings |
| Broadcast to workers | `world_model` + `actor` | `local_world_model` + `actor` only (`global_world_model` never leaves the learner) |
| Worker→learner IPC | direct manager methods | one `service()` proxy exposing the same methods |
| `max_agents` | n/a | fixed at learner start, either from `agent.max_agents` or (if unset) derived from `sweep.flows` (see `_max_flow_count`); all joint tensors are padded/masked to this width regardless of how many flows are actually active in an episode |
