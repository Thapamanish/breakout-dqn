# Atari Breakout · Rainbow-lite DQN

**Status** · Archived.

A reinforcement-learning coursework project with a trained checkpoint, recorded gameplay, and a documented Atari Breakout evaluation. The saved checkpoint reported a mean score of **505.96 over 100 episodes** on the instructor’s evaluation protocol.

[Watch the gameplay clip](assets/breakout_champion_753.mp4) or open the [training comparison figure](assets/experiment_stages_eval.png). The original animated preview and evaluation steps are preserved below.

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

## Performance Highlights & Experiment Details

| Milestone / Architecture | 100-Episode Mean | Peak Single Episode | Experiment Notes |
| :--- | :---: | :---: | :--- |
| **Course Threshold Requirement** | > 40.00 | — | Minimum passing benchmark |
| **Dueling Double-DQN Baseline** | 360.36 | 412.0 | Nature CNN + dueling heads + Double DQN |
| **Prioritized Experience Replay (PER)** | 346.88 | 390.0 | Proportional prioritized replay buffer |
| **C51 + NoisyNet (Target interval 8K)** | 359.50 | 410.0 | Categorical distributional RL + NoisyLinear |
| **C51 + NoisyNet (Target interval 2K)** | 446.30 | 545.0 | Tightened target synchronization interval |
| **NoisyNet Hyperparameter Calibration** | 462.58 | 610.0 | Calibrated exploration noise parameters |
| **Final Checkpoint SWA Blend (`dqn_model.pth`)** | **505.96** | **753.0** | **Stochastic Weight Averaging (Submitted)** |

---

## Quickstart & Evaluation

### 1. Download & Install Dependencies

```bash
git clone https://github.com/Thapamanish/breakout-dqn.git
cd breakout-dqn

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Evaluation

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

To record evaluation gameplay videos locally:

```bash
python3 main.py --test_dqn --model_path dqn_model.pth --record_video
```

---

## Architectural Details & Innovations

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
Performance progression comparing 2,000-step versus 8,000-step target update intervals across training:

<p align="center">
  <img src="assets/checkpoint_eval_vs_steps.png" alt="Checkpoint Evaluation vs Steps" width="700" />
</p>

---

## Repository Structure

```text
breakout-dqn/
├── assets/
│   ├── breakout_champion_753.gif     # Animated preview of 753.0 record episode
│   ├── breakout_champion_753.mp4     # Continuous MP4 gameplay video
│   ├── experiment_stages_eval.png    # Experiment stages progress chart
│   └── checkpoint_eval_vs_steps.png  # Evaluation scores vs environment steps
├── dqn_model.pth                     # Trained champion model checkpoint (38.56 MB)
├── main.py                           # [Protected] Entry point for training and testing
├── test.py                           # [Protected] Official evaluation loop (100 episodes)
├── agent.py                          # [Protected] Base agent interface
├── agent_dqn.py                      # Student DQN agent implementation
├── dqn_model.py                      # Neural network architectures (DQN, RainbowDQN)
├── argument.py                       # CLI parsing and default hyperparameters
├── rainbow_train.py                  # Distributed multi-worker Rainbow-lite trainer
├── rainbow_utils.py                  # Prioritized replay, SumTree, and C51 projection
├── environment.py                    # [Protected] Gymnasium environment wrapper
├── atari_wrapper.py                  # [Protected] DeepMind Atari frame transformations
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Git exclusion rules
└── README.md                         # Project documentation and experiment details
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

---

## License & Acknowledgments

Course project for SDSU CS654 Reinforcement Learning. Developed using [Gymnasium](https://gymnasium.farama.org/) and [PyTorch](https://pytorch.org/).
