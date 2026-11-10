# Atari Breakout — Rainbow-lite Deep Q-Network (DQN)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-Atari-green.svg)](https://gymnasium.farama.org/)
[![Evaluation Score](https://img.shields.io/badge/Evaluation%20Mean-505.96-brightgreen.svg)]()
[![Max Episode Score](https://img.shields.io/badge/Peak%20Episode-753.0-gold.svg)]()
[![Target Requirement](https://img.shields.io/badge/Requirement->40.0%20(Passed%2012.6x)-success.svg)]()

> **SDSU CS654 Reinforcement Learning — Project 3**  
> **Author:** Manish Thapa  
> **Final Model:** [`dqn_model.pth`](dqn_model.pth) (38.56 MB)  
> **Evaluation Mean:** **505.96** over 100 test episodes (Instructor seed `11037`)  
> **Peak Episode Score:** **753.0** (clears entire first brick wall + deep into second wall)

---

## Champion Gameplay Showcase (753.0 Peak Score)

The animated capture below shows the final submitted checkpoint [`dqn_model.pth`](dqn_model.pth) playing Atari Breakout on evaluation seed `11037` (Episode 2). The agent tunnels along the left wall, sends the ball into the upper cavity, completely clears the first 108-brick wall (576 points), and continues 177 points into the second wall before terminating.

<p align="center">
  <img src="assets/breakout_champion_753.gif" alt="Breakout Champion 753.0 Score Gameplay" width="360" />
</p>

*Full continuous MP4 video available at [`assets/breakout_champion_753.mp4`](assets/breakout_champion_753.mp4).*

---

## Performance Highlights

| Milestone / Architecture | 100-Episode Mean | Peak Single Episode | Status |
| :--- | :---: | :---: | :---: |
| **Course Threshold Requirement** | > 40.00 | — | Minimum Target |
| **Dueling Double-DQN Baseline** | 360.36 | 412.0 | Completed |
| **Prioritized Experience Replay (PER)** | 346.88 | 390.0 | Completed |
| **C51 + NoisyNet (Target interval 8K)** | 359.50 | 410.0 | Completed |
| **C51 + NoisyNet (Target interval 2K)** | 446.30 | 545.0 | Completed |
| **NoisyNet Hyperparameter Calibration** | 462.58 | 610.0 | Completed |
| **Final Checkpoint SWA Blend (`dqn_model.pth`)** | **505.96** | **753.0** | **Submitted Deliverable** |

<p align="center">
  <img src="assets/screenshot_terminal.png" alt="Official Evaluation Terminal Output" width="720" />
</p>

---

## Quickstart & Evaluation

### 1. Environment Setup

```bash
git clone https://github.com/Thapamanish/breakout-dqn.git
cd breakout-dqn

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Official Evaluation

The evaluation tests the agent over 100 episodes (5 lives per episode) seeded with `11037`:

```bash
python3 main.py --test_dqn --model_path dqn_model.pth
```

Expected output:
```text
Loaded trained model from dqn_model.pth on cuda
100%|█████████████████████████████████████████| 100/100 [04:12<00:00, 2.52s/it]
Run 100 episodes for 5 lives each
Mean: 505.96
Highest Episode: 753.0
```

### 3. Record Gameplay Video

To record and stitch high-scoring evaluation gameplay into MP4 and GIF:

```bash
python3 record_champion_video.py
```
This produces:
- `assets/breakout_champion_753.mp4` (full continuous MP4)
- `assets/breakout_champion_753.gif` (animated GIF)

---

## Architectural Enhancements

The champion agent combines key components of DeepMind's Rainbow DQN architecture tailored for Atari Breakout:

```
Input: 4 stacked 84x84 grayscale frames
  │
  ▼
Conv1: 32 filters, 8x8, stride 4, ReLU  ──> (32 x 20 x 20)
  │
  ▼
Conv2: 64 filters, 4x4, stride 2, ReLU  ──> (64 x 9 x 9)
  │
  ▼
Conv3: 64 filters, 3x3, stride 1, ReLU  ──> (64 x 7 x 7)
  │
  ▼
Flatten: 3,136 features
  ├──> Value Head:        NoisyLinear(3136 -> 512) -> ReLU -> NoisyLinear(512 -> 51)
  └──> Advantage Head:    NoisyLinear(3136 -> 512) -> ReLU -> NoisyLinear(512 -> 4 x 51)
```

1. **Categorical Distributional RL (C51):** Replaces scalar value expectations with 51 discrete probability atoms spanning $[-10, 10]$, mitigating value estimation variance during tunneling breakthroughs.
2. **Dueling Architecture:** Separates state-value $V(s)$ and advantage $A(s, a)$ distributions, accelerating learning in states where action choice has little immediate consequence.
3. **Noisy Networks for Exploration (NoisyNet):** Replaces $\epsilon$-greedy exploration with learnable parametric Gaussian noise on linear layers, enabling state-dependent, temporally consistent exploration.
4. **Double-DQN Action Selection:** Uses the online network for greedy action selection and the target network for distribution projection, eliminating overoptimism.
5. **Tightened Target Sync Interval (2,000 updates):** Updating the target network every 2,000 gradient steps dramatically outperformed the standard 8,000 interval, pushing evaluation scores from 359.50 to 446.30.
6. **Stochastic Weight Averaging (SWA):** Blends high-performing checkpoints near training convergence to produce smoother value landscapes and robust paddle trajectories.

---

## Experimental Progress & Visualizations

### Performance Across Experiment Stages
Comparison of mean evaluation reward across successive architectural stages:

<p align="center">
  <img src="assets/experiment_stages_eval.png" alt="Evaluation Performance Across Experiment Stages" width="700" />
</p>

### Checkpoint Evaluation vs. Environment Steps
Performance progression comparing 2,000-step versus 8,000-step target update intervals:

<p align="center">
  <img src="assets/checkpoint_eval_vs_steps.png" alt="Checkpoint Evaluation vs Steps" width="700" />
</p>

### Rubric 30-Episode Rolling Mean Learning Curve
Rolling mean training curve over 30 consecutive episodes:

<p align="center">
  <img src="assets/learning_curve_30ep.png" alt="30-Episode Rolling Mean Learning Curve" width="700" />
</p>

---

## Repository Structure

```text
breakout-dqn/
├── assets/
│   ├── breakout_champion_753.gif     # Animated preview of 753.0 record episode
│   ├── breakout_champion_753.mp4     # Continuous MP4 gameplay video
│   ├── screenshot_terminal.png       # Terminal verification screenshot
│   ├── experiment_stages_eval.png    # Experiment stages bar chart
│   ├── checkpoint_eval_vs_steps.png  # Evaluation scores vs environment steps
│   └── learning_curve_30ep.png       # 30-episode rolling mean curve
├── dqn_model.pth                     # Final submitted model checkpoint (38.56 MB)
├── manish_thapa_hw3.pdf              # Full PDF project report
├── manish_thapa_hw3.tex              # LaTeX source document
├── agent_dqn.py                      # Student DQN agent implementation
├── dqn_model.py                      # Neural network architectures (DQN, RainbowDQN)
├── argument.py                       # CLI parsing and default hyperparameters
├── rainbow_train.py                  # Distributed multi-worker Rainbow-lite trainer
├── rainbow_utils.py                  # Prioritized replay, SumTree, and C51 projection
├── main.py                           # [Protected] Entry point for training/testing
├── test.py                           # [Protected] Evaluation harness (100 episodes)
├── environment.py                    # [Protected] Gymnasium environment wrapper
├── atari_wrapper.py                  # [Protected] DeepMind Atari frame transformations
├── agent.py                          # [Protected] Base agent class
├── package_submission.sh             # Submission packager & integrity verification
├── plot_real_learning_curve.py       # Visualization generator script
├── record_champion_video.py          # Script to record and stitch champion gameplay
├── combine_videos.py                 # Video concatenation utility
├── report_hw3.ipynb                  # Interactive Jupyter notebook report
├── requirements.txt                  # Python dependencies
└── tests/
    └── test_nstep.py                 # Unit tests for multi-step return buffer
```

> **Note on Protected Files:**  
> The 5 instructor-provided files (`main.py`, `test.py`, `environment.py`, `atari_wrapper.py`, and `agent.py`) remain completely unchanged from the course baseline (`git diff 764fce9..HEAD` is 0 bytes).

---

## Training from Scratch

To train the Rainbow-lite agent:

```bash
python3 rainbow_train.py \
  --workers 2 \
  --max_steps 5000000 \
  --target_update_frequency 2000 \
  --output rainbow_model.pth
```

To run unit tests:

```bash
python3 tests/test_nstep.py
```

To build and verify the course submission archive (`manish_thapa_hw3.zip`):

```bash
bash package_submission.sh
```

---

## License & Acknowledgments

Course project for SDSU CS654 Reinforcement Learning. Developed using [Gymnasium](https://gymnasium.farama.org/) and [PyTorch](https://pytorch.org/).
