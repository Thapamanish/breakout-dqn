# Breakout DQN experiment log

This is the working record for the Project 3 report. Scores are game rewards
over five lives per evaluation episode. The course submission must leave
`test.py`, `environment.py`, `atari_wrapper.py`, `main.py`, and `agent.py`
unchanged; model changes belong in `agent_dqn.py` and `dqn_model.py`.

## Confirmed experiments

| ID | Model / setup | Training or evaluation setup | Result | Decision |
| --- | --- | --- | --- | --- |
| E1 | `per_finetune_10m.pth` | 100 evaluation episodes | Mean **346.88**; 42:18 evaluation time | Strong trained checkpoint; retained. |
| E2 | Evaluation escape maneuver | A deterministic paddle sweep after a long interval with no positive reward | 100-episode mean **400.76** in the recorded run | Improved that recorded evaluation, but the video still showed repeated late-game trajectories. It is disabled by default because it is a brittle evaluation heuristic, not a learned improvement. |
| E3 | `safe_gpu0_final.pth` | 20 diagnostic evaluation episodes, no scripted escape | Mean **360.55** | Current protected learned baseline. Do not overwrite. |
| E4 | `dqn_3step_5m.pth` | Fresh 5M-step Dueling Double DQN + PER + 3-step return run; server restart resumed from the 4.75M checkpoint | 20-episode mean **35.30** | Rejected. The fresh 3-step training configuration did not learn a useful policy. |
| E5 | `safe_gpu0_3step_finetune_1m.pth` | Fine-tuned E3 weights for 1M steps with PER, 3-step returns, lr `2.5e-5`, epsilon `0.15 -> 0.02` | 20-episode mean **149.25** | Rejected. Adding 3-step targets to this baseline degraded the policy. |
| E6 | `rainbow_c51_noisy_5m.pth` | 5M-step Rainbow-lite (Dueling C51, NoisyNet, Double DQN, PER, `n_step=1`, `target_update=8000`) | 100-episode official mean **359.50** (`1250k`: 25.28, `1500k`: 37.58) | Established the 5M Rainbow-lite baseline. |
| E7 | `rainbow_n3_1500k.pth` vs `rainbow_target2k_1500k.pth` | Controlled 1.5M-step A/B comparison against E6 (`n_step=3, target_update=8000` vs `n_step=1, target_update=2000`) | 100-episode official means at `1250k` / `1500k`: `n3` = **64.27** / **71.96**; `target2k` = **54.06** / **147.98** | `target2k` strongly outperformed both baseline and `n=3` by 1.5M steps (+110.40 over baseline). |
| E8 | `rainbow_n3_t2k_1500k.pth` | Combined `n_step=3` + `target_update=2000` for 1.5M steps | 9-episode proxy curve: `250k` 17.14, `500k` 26.18, `750k` 76.22, `1000k` 51.98, `1250k` **81.82**, `1500k` **57.26** | Rejected. Faster early rise through 750k, but plateaued well below `n=1, target2k` (`147.98` at 1.5M). |
| E9 | `rainbow_target2k_5m_3500k.pth` | Resumed `rainbow_target2k_1500k.pth` to 5M steps (`n_step=1, target_update=2000`) | 100-episode official mean **446.30** (`1750k`: 176.18, `2000k`: 217.76, `2500k`: 277.16, `3500k`: **446.30**; min episode 327, 34 episodes at 590) | **New best official checkpoint (+86.80 over 5M baseline).** Retained and protected. |

### Interpretation

The baseline already far exceeds the 40-point mean required for full model
credit. The two 3-step candidates performed worse, so no 3-step checkpoint
will be used for submission. The observed leaderboard score of 723 came from
systematic CNN/Dueling-DQN tuning; the course also links the Rainbow DQN paper.

`E2` should not be treated as a controlled comparison against `E1`: the
terminal capture did not preserve the exact checkpoint name for every earlier
run. The reproducible learned baseline is `safe_gpu0_final.pth` in E3.

In the Rainbow-lite series (`E6`–`E9`), reducing the target-network sync interval
from 8,000 to 2,000 gradient updates (`target2k`) accelerated value propagation
dramatically: official 100-episode performance rose from `37.58` to `147.98` at
1.5M steps, `277.16` at 2.5M steps, and **`446.30`** at 3.5M steps
(`rainbow_target2k_5m_3500k.pth`), surpassing the 5M baseline (`359.50`) by
`+86.80` points. Across all 100 official episodes, `rainbow_target2k_5m_3500k.pth`
scores between `327` and `590` (reaching the second brick wall at `590` points in
34/100 episodes).

## Next experiment plan

### P1 — Rainbow-lite leaderboard candidate (Completed)

Implemented and trained through `agent_dqn.py`, `dqn_model.py`, and
`rainbow_train.py`, reaching `359.50` official mean at 5M steps (`E6`).

### P2 — Controlled propagation experiments (Completed)

1. **`P2-A` (`n_step=3`)**: Helped before 1M steps (`64.27` at 1.25M, `71.96` at 1.5M),
   and when combined with `target2k` (`E8`) peaked at `81.82` proxy at 1.25M before
   dropping to `57.26` at 1.5M. Multi-step returns without off-policy correction
   introduce variance/bias under NoisyNet exploration in Breakout.
2. **`P2-B` (`target_update_frequency=2000`)**: Decisively succeeded (`E7`, `E9`),
   reaching **`446.30`** official 100-episode mean at 3.5M steps.

### P3 — Stabilizing late-game play from `rainbow_target2k_5m_3500k.pth` toward 723

Analysis of `rainbow_target2k_5m_3500k.pth` (`446.30`) reveals two high-leverage
bottlenecks:
1. **NoisyNet test-time noise freeze**: `Agent_DQN._build_networks` calls
   `self.target_net.eval()` but leaves `self.online_net` in training mode
   (`self.online_net.training == True`). As a result, `NoisyLinear.forward`
   uses `weight_mu + weight_sigma * weight_epsilon` with the single random
   `weight_epsilon` vector saved in the checkpoint buffer at the moment of
   checkpointing.
2. **Late-game learning rate & replay stability**: After 3.5M steps at
   `lr=6.25e-5` and `replay_capacity=100,000`, policies oscillate between 250K
   checkpoints (`3500k`: 446.30, `3750k`: 251.82, `4000k`: 341.92). Fine-tuning
   from `rainbow_target2k_5m_3500k.pth` with a reduced learning rate (`1.5e-5`),
   larger replay buffer (`200,000`), and denser 50K checkpointing allows us to
   capture peak second-wall trajectories while zeroing saved `weight_epsilon`
   buffers for noiseless deterministic evaluation.

