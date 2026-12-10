# Algorithm Quick Reference

One section per algorithm in Alfa-d. Each algorithm is paired with an agent (which owns the environment, datasets and encoder) and an encoder from the registry. Sub-models, losses and schedules are those of `src/alfa_d/algorithms/<algo>/main.py`; knobs are taken from `configs/algorithm/<algo>.yaml` (suite-specific values in `configs/config_overrides/algorithm/<suite>/<algo>.yaml`). Watch-metrics are the first-look training diagnostics logged by each algorithm.

### PPO
- **idea**: on-policy actor-critic with clipped surrogate objective, trained on the env's dense reward (used as the reference upper bound, not an IfO method).
- **loss**: `loss_actor + critic_loss_coef * loss_critic - entropy_coef * entropy`, where `loss_actor = -min(ratio * GAE, clip(ratio, 1±clip_range) * GAE)` and `loss_critic = SmoothL1(value, returns)`.
- **schedule**: per outer iter — collect `collection_steps` env steps, compute GAE returns/advantages, run `rl_epochs_per_iter` epochs of minibatch updates (`rl_batch_size`) on policy+value.
- **submodels**: policy_net (Gaussian, learnable log_std), value_net.
- **knobs**: `rl_lr`, `rl_epochs_per_iter`, `clip_range`, `entropy_coef`, `gae_lambda`.
- **watch**: `PPO/explained_variance`, `PPO/approx_kl`, `PPO/clip_fraction`, `PPO/policy_std`, `PPO/value_error`.

### LAPO
- **idea**: latent-action PPO — learn a VQ-quantized latent inverse-dynamics + world-model from observation-only data, BC a latent policy on expert obs, then fine-tune online via an action-decoder mapping latent→real actions.
- **loss**: latent IDM = `mse(world_model(obs, z), next_obs) + vq_loss`; latent BC = `-log_prob(z|s) - entropy_coef*entropy`; action decoder = same BC form on (latent_action → real_action).
- **schedule**: stage 1 pretrain latent IDM+WM for `idm_epochs`; stage 2 label expert demos, train latent policy for `policy_epochs`; stage 3 online — each iter collect `collection_steps`, retrain action decoder for `action_decoder_epochs`.
- **submodels**: inverse_model (VQ encoder), world_model, latent_policy_net, action_decoder.
- **knobs**: `idm_lr`, `idm_epochs`, `policy_epochs`, `network.latent_action_dim`, `network.vq_config.{num_embs,commitment_cost}`.
- **watch**: `latent_idm/vq_perplexity`, `latent_idm/vq_dead_frac`, `latent_idm/mse_loss`, `action_decoder/heldout_mse` vs `train_mse`.

### LABCO
- **idea**: BCO variant — train a forward inverse-dynamics-style model on agent transitions (no VQ, no world model), label expert demos with it, then BC a policy on (expert_obs → inferred_action).
- **loss**: IDM/decoder = `-log_prob(action | obs, next_obs, robot_emb) - entropy_coef*entropy`; policy = same negative-log-prob form on labeled expert data.
- **schedule**: per outer iter — collect `pre_training_transitions` first iter then `alpha*pre_training_transitions` after; train IDM+decoder for `inverse_model_epochs_per_iter`; relabel expert demos; train policy for `policy_epochs_per_iter`.
- **submodels**: inverse_model, action_decoder, policy_net.
- **knobs**: `inverse_model_lr`, `inverse_model_epochs_per_iter`, `policy_epochs_per_iter`, `alpha` (per-iter data ratio), `pre_training_transitions`.
- **watch**: `inverse_model/heldout_mse` vs `train_mse`, `inverse_model/pred_std`, `policy/train_mse`, `policy/pred_std`.

### GAIFO
- **idea**: GAIL-from-observations, state-only variant — discriminator separates expert vs agent single observations conditioned on the task embedding (the original GAIFO uses `(s, s')` transitions); its sigmoid score becomes the PPO reward.
- **loss**: discriminator = `BCEWithLogits(D(s, task_emb), is_expert)`; policy = PPO clipped surrogate using `r = -log(1 - D)` as reward.
- **schedule**: per outer iter — collect `collection_steps`; every `discriminator_update_freq` iters run `discriminator_epochs_per_iter` epochs of disc updates; then `rl_epochs_per_iter` PPO epochs.
- **submodels**: discriminator (optionally spectral-normed), policy_net, value_net.
- **knobs**: `discriminator_lr`, `discriminator_epochs_per_iter`, `discriminator_update_freq`, `network.use_spectral_norm`, `rl_epochs_per_iter`.
- **watch**: `discriminator/expert_acc` & `agent_acc`, `discriminator/reward_saturation`, `discriminator/logit_gap`, `PPO/explained_variance`.

### DIFO
- **idea**: diffusion-imitation-from-observation — discriminator is a U-Net with two denoising heads (expert vs agent) whose MSE gap drives the imitation logit; otherwise PPO on the resulting reward.
- **loss**: discriminator = `mse_weight * (mse_expert_head - mse_agent_head, weighted) + bce_weight * BCE(logits, label)`, logits scaled by `logits_scale`; policy = PPO clipped surrogate.
- **schedule**: per outer iter — collect `collection_steps`; every `discriminator_update_freq` iters run `discriminator_epochs_per_iter` disc epochs (diffusion noise schedule of `diffusion_steps`); then `rl_epochs_per_iter` PPO epochs.
- **submodels**: discriminator (U-Net w/ time embedding, two MSE heads), policy_net, value_net.
- **knobs**: `discriminator_lr`, `discriminator_epochs_per_iter`, `logits_scale`, `mse_weight` (and `mse_pos_weight`/`mse_neg_weight`), `diffusion_steps`.
- **watch**: `discriminator/mse_expert_head` vs `mse_agent_head`, `discriminator/logit_gap`, `discriminator/reward_saturation`, `discriminator/expert_acc`/`agent_acc`.

### SMODICE
- **idea**: DICE-family — discriminator yields a pseudo-reward, fit a value function via the convex dual (`f*`-transformed TD residual), and policy is weighted-BC with `w = f*'(TD-residual)`.
- **loss**: disc = `BCEWithLogits`; value = `(1-γ)·E[V(s0)] + E[f*(r + γV(s') - V(s))]`; policy = `-(w · log_prob) - α·entropy` (+ optional alpha auto-tune).
- **schedule**: per outer iter — collect `collection_steps`; one pass of `discriminator_epochs` disc updates; label transitions with pseudo-reward; then `value_epochs == policy_epochs` joint value+policy updates (default `joint_update: true`).
- **submodels**: discriminator, value_net, policy_net (+ optional learnable alpha).
- **knobs**: `value_lr`, `value_epochs`, `policy_lr`, `policy_epochs`, `discriminator_lr`, `alpha` / `auto_entropy_tuning`.
- **watch**: `value_policy/w_ess`, `value_policy/w_zero_frac`, `value_policy/w_max`, `value_policy/td_mean`/`td_std`, `discriminator/expert_acc`/`agent_acc`.

### OSMODICE
- **idea**: SMODICE + orthogonal value update — splits the dual loss into forward/backward residuals and projects the backward gradient orthogonal to the forward one before stepping (controlled by `lambda`, `eta`, `tau`).
- **loss**: disc = `BCE`; value = `Lambda·forward_dual + Lambda·eta·(backward⊥forward) + (1-Lambda)·V(s)`; policy = weighted BC `-(w · log_prob) - α·entropy`.
- **schedule**: per outer iter — collect, `discriminator_epochs` disc updates, label transitions, then `value_epochs == policy_epochs` joint updates (forward+backward dual passes with retained graphs, then orthogonal projection).
- **submodels**: discriminator, value_net (shared encoder), policy_net, value_target (soft `tau`).
- **knobs**: `lambda`, `eta`, `tau`, `value_lr`, `policy_lr`.
- **watch**: `value_policy/w_ess`, `value_policy/value_forward_loss`/`value_backward_loss`, `value_policy/value_mean`/`value_std`, `value_policy/td_mean`.

### DILO
- **idea**: OSMODICE without a discriminator — learns a state-pair Q from `(s, s')` directly using forward/backward dual residuals mixed expert↔agent by `beta`, then weighted-BC policy.
- **loss**: value (no disc) = `Lambda·forward + Lambda·eta·backward⊥forward + (1-Lambda)·V`, each side a `β·f*(gt_residual) + (1-β)·f*(residual) - (1-β)·residual`; policy = `-(w · log_prob) - α·entropy`.
- **schedule**: per outer iter — collect `collection_steps`, recompute `next_next_observation`, then `update_epochs == policy_epochs` joint value+policy updates over zipped expert/agent dataloaders.
- **submodels**: q_net (state-pair), q_target (soft `tau`), policy_net.
- **knobs**: `lambda`, `eta`, `beta`, `tau`, `update_epochs`.
- **watch**: `value_policy/w_ess`, `value_policy/value_forward_loss` vs `value_backward_loss`, `value_policy/value_mean`/`value_std`, `value_policy/v_loss`.

### IQLearn
- **idea**: soft-Q imitation — Q implicitly encodes the imitation reward via `r = Q(s,a) - γV(s')`, trained off-policy SAC-style; expert actions for the action-less expert are supplied by a pre-trained inverse-dynamics model.
- **loss**: critic = `-E_expert[Q - γV] + (1-γ)·E[V_expert] + reg_mult·E[reward²]` (χ² penalty); actor = SAC `(α·log_prob - Q).mean()`; alpha auto-tune `-(log_α·(log_prob+target_entropy).detach())`.
- **schedule**: pretrain IDM (`idm_init_steps` collected, `idm_init_epochs` epochs); then per-env-step single-step SAC — sample combined expert+agent batch, update critic, every `policy_update_interval` update actor, every `target_update_interval` soft-update targets.
- **submodels**: inverse_model, q_net (twin), q_target, policy_net (tanh-squashed Gaussian), learnable alpha.
- **knobs**: `reg_mult`, `q_lr`, `policy_lr`, `tau`, `alpha` / `auto_entropy_tuning`.
- **watch**: `critic/mean_Q_expert` vs `mean_Q_agent`, `critic/chi2_loss` vs `q_loss`, `critic/reward_expert` vs `reward_agent`, `actor/action_saturation`, `actor/entropy`.

### LSIQ
- **idea**: Least-Squares IQ-Learn — same soft-Q setup as IQLearn but expert Q is pulled toward a hard upper bound `q_max = 1/(reg_mult·(1-γ))` (and `-q_max` lower bound) by MSE, eliminating the unbounded reward target.
- **loss**: critic = `MSE(Q_expert, q_max) + E_agent[V] + reg_mult·E_agent[reward²]`; actor = SAC `(α·log_prob - Q).mean()`; alpha auto-tune as in IQLearn.
- **schedule**: pretrain IDM (`idm_init_steps`/`idm_init_epochs`); then per-env-step — sample combined batch, critic update, every `policy_update_interval` actor, every `target_update_interval` target soft-update.
- **submodels**: inverse_model, q_net (twin), q_target, policy_net, learnable alpha.
- **knobs**: `reg_mult` (controls clamp width), `q_lr`, `policy_lr`, `tau`, `alpha` / `auto_entropy_tuning`.
- **watch**: `critic/v_clamp_frac`, `critic/mean_Q_expert` vs `mean_Q_agent`, `critic/chi2_loss`, `actor/action_saturation`, `actor/entropy`.
