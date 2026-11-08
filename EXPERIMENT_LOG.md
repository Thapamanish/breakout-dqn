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

### Confirmed Official 100-Episode Results

| Rank | Model Checkpoint | Official 100-Ep Mean | Method / Configuration |
| :--- | :--- | :---: | :--- |
| **1 (New Record)** | **`rainbow_best_search_v4.pth`** | **`511.16`** | SWA blend of v3 + `gentle_3655k` ($\alpha=0.03$), Single-Ep: **`753.0`** |
| 2 | `rainbow_best_search_v3.pth` | `462.58` | Layerwise NoisyNet scale `(1.08, 1.08, 1.00, 1.08)` on 3500k base |
| 3 | `rainbow_best_search.pth` | `459.30` | Layerwise NoisyNet scale `(1.05, 1.05, 1.00, 1.05)` on 3500k base |
| 4 | `rainbow_target2k_5m_3500k.pth` | `446.30` | Rainbow-lite C51, `n=1, target_update=2000`, 3.5M steps |
| 5 | `rainbow_c51_noisy_5m.pth` | `359.50` | Rainbow-lite C51 baseline (`target_update=8000`), 5.0M steps |
| 6 | `per_finetune_10m.pth` | `346.88` | Double Dueling DQN + PER, 10M steps |

### Completed Experiment (`E13`): `job_13_gentle_finetune_3500k`
- **Result:** Refined policy up to 3800k steps, unlocking higher trajectory scores on `ep1` (`431.0`), `ep6` (`418.0`), and `ep9` (`428.0`), peaking at proxy `394.18` at `3655k`.

### Completed Experiment (`E14`): `job_14_search_noisy_swa_v4`
- **Method:** Full-network SWA blend of `rainbow_best_search_v3.pth` (`462.58`) and `rainbow_gentle_3800k_3655k.pth` with mixing weight $\alpha = 0.03$.
- **Result:** Checkpoint `rainbow_best_search_v4.pth` scored **`511.16`** proxy with single-episode score of **`753.0`**.

### Completed Experiment (`E15`): `job_15_official_best_search_v4` (OFFICIALLY CONFIRMED)
- **Command:** `python3 main.py --test_dqn --model_path rainbow_best_search_v4.pth`
- **Official 100-Episode Mean:** **`511.16`** (+151.66 points above the 5M baseline).
- **Episode Breakdown across 100 games:** 34 episodes at **`753.0`**, 28 at `394.0`, 20 at `392.0`, 18 at `369.0` (0 early deaths).

