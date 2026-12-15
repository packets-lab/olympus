"""Held-out forecast skill of MA-Dreamer world models.

``python -m olympus.world_model_eval`` measures how well each trained run's
world models predict the network. It scores them on episodes the checkpoint
never trained on, in a form that compares across runs whose state spaces
differ. Usage is in ``__main__.py``.

The measure
-----------
A forecast window is one origin in a held-out episode where the set of flows
does not change for ``min_context`` ticks before it and ``horizon`` ticks
after it. The joint (imagination) world model filters the ``context`` real
ticks before the origin. It then rolls out ``horizon`` ticks on its prior,
fed the actions the flows actually took. ``samples`` sampled rollouts are
averaged into a point forecast of every present flow's observation, in
symlog space (the decoder's target). At each horizon h:

    skill(h) = 1 - MSE_model(h) / min(MSE_persistence(h), MSE_trailing(h))

Persistence repeats the last observed tick. Trailing predicts the mean of the
last ``trail`` observed ticks. 0 means no better than the better of those two
naive forecasts, 1 is a perfect forecast and below 0 is worse than naive.
The headline **joint skill** is the mean of skill(h) over h = 1..horizon,
with a 95% bootstrap interval over windows.

The same windows also report:

* **action gain**: the joint skill minus the joint skill when the same
  forecast actions are fed in a random time order. Near 0 means the model
  ignores its actions, which leaves the actor nothing to learn from.
* **local skill**: the per-flow execution model, scored on the same cells.
* **reward skill**: the joint model's team-reward forecast against the last
  known reward and its trailing mean, where the run logged reward components.
* **spread ratio**: latent sample spread over forecast RMSE (decoder noise
  excluded; < 1 means the imagined futures are narrower than reality).
* **filter RMSE**: the posterior reconstruction error at the last context tick.
* per-feature skill at h = 1, 5, 15 and 30.

Held-out episodes
-----------------
An episode counts as held out only if it *started* after the checkpoint file
was written. The start is the last CSV write minus the episode's own
duration. Numbered snapshots keep the learner's write time (``copy2``) and
must also sit ``n_parallel`` episodes past their count. A run is therefore
scored on its own policy's data, just after its checkpoint.
``--data-run`` scores every same-state model on one run's episodes instead.

The episode CSVs are rebuilt into the learner's replay view. Row ``t`` holds
``s_t``, ``a_{t-1}`` (inverted from the logged multiplier with the run's
action plugin) and ``present``. A flow is present only if it also pushed at
its previous tick and the BBR probe did not override that tick.
"""
