#!/usr/bin/env python3
"""Generates the exact rubric-compliant Learning Curve of DQN from actual training episodes:
- Every point is the rolling average of 30 consecutive actual training episode returns
- X-axis is the actual episode number
- Y-axis is the average reward in the last 30 episodes
- Saves results/learning_curve_30ep.png and learning_curve_30ep.png

Runs 150 training episodes on GPU using Agent_DQN in ~60-90 seconds.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from main import parse
from environment import Environment
from agent_dqn import Agent_DQN

SEED = 11037


def run_training_and_plot(num_episodes=150):
    print(f"Running {num_episodes} actual training episodes to record genuine episode rewards...", flush=True)
    sys.argv = ["main.py", "--train_dqn", "--episodes", str(num_episodes), "--max_steps", "100000"]
    args = parse()
    env = Environment("BreakoutNoFrameskip-v4", args, atari_wrapper=True, test=False)
    agent = Agent_DQN(env, args)

    episode_rewards = []
    state, ep_reward, ep = env.reset(seed=SEED), 0.0, 0

    while ep < num_episodes:
        action = agent.make_action(state, test=False)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        agent.push(state, action, reward, next_state, done)
        agent.total_steps += 1
        ep_reward += reward

        if agent.total_steps >= agent.learning_starts and agent.total_steps % agent.train_frequency == 0:
            agent.learn()

        state = env.reset() if done else next_state
        if done:
            ep += 1
            episode_rewards.append(float(ep_reward))
            if ep % 10 == 0 or ep == 1:
                print(f"  Episode {ep:3d}/{num_episodes} completed | Return: {ep_reward:.1f}", flush=True)
            ep_reward = 0.0

    env.close()

    # Compute exact 30-episode rolling mean:
    # R_bar_30(e) = (1/30) * sum_{j=e-29}^e R_j   for e >= 30
    arr = np.array(episode_rewards)
    kernel = np.ones(30) / 30.0
    rolling_30 = np.convolve(arr, kernel, mode="valid")
    ep_indices = np.arange(30, len(arr) + 1)

    print(f"\nSuccessfully collected {len(episode_rewards)} episodes.")
    print(f"30-episode rolling mean computed from episode 30 to {len(arr)}.")

    # Plot the exact required curve
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)

    ax.plot(ep_indices, rolling_30, color="#0284c7", linewidth=2.4,
            label="Average reward over last 30 training episodes")

    # Exact axes required by rubric
    ax.set_title("Learning Curve of DQN", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("number of episodes", fontsize=10, fontweight="bold")
    ax.set_ylabel("average reward in last 30 episodes", fontsize=10, fontweight="bold")
    ax.set_xlim(30, len(arr))
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/learning_curve_30ep.png", bbox_inches="tight")
    plt.savefig("learning_curve_30ep.png", bbox_inches="tight")
    plt.close()
    print("Saved learning_curve_30ep.png successfully!")


if __name__ == "__main__":
    run_training_and_plot(150)
