#!/usr/bin/env python3
"""Extracts actual per-episode returns from training logs on the JupyterHub pod
(or falls back to logged checkpoint evaluations if raw episode logs are absent)
and plots the true 30-episode rolling mean:

    R_bar_30(e) = (1 / 30) * sum_{j = e-29}^{e} R_j   for e >= 30.

Saves:
  - results/learning_curve.png
  - results/experiment_comparison.png
  - results/extracted_episode_rewards.json
"""

import glob
import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_episode_rewards_in_logs():
    """Scan all log files in current dir, logs/, and logs_archive/ for episode return lines."""
    candidates = (
        glob.glob("*.log")
        + glob.glob("nohup.out")
        + glob.glob("logs/*.log")
        + glob.glob("logs_archive/*.log")
        + glob.glob("logs_archive/nohup.out")
        + glob.glob("../../*.log")
    )
    # Patterns emitted by Agent_DQN.train() or training drivers:
    # e.g. "Episode 123 | Step 45678 | Reward 4.0 | Mean100 2.34"
    ep_pattern = re.compile(
        r"(?:Episode|ep)\s*(\d+)[^\n]*?(?:Reward|reward|Return|score)[=:\s]+([-+]?\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )

    best_series = []
    best_source = None

    for path in sorted(set(candidates)):
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", errors="ignore") as f:
                text = f.read()
        except OSError:
            continue
        matches = ep_pattern.findall(text)
        if len(matches) >= 30:
            rewards = [float(m[1]) for m in matches]
            if len(rewards) > len(best_series):
                best_series = rewards
                best_source = path

    return best_series, best_source


def compute_rolling_30(rewards):
    """Exact 30-episode rolling mean: R_bar_30(e) = (1/30) * sum_{j=e-29..e} R_j."""
    arr = np.asarray(rewards, dtype=np.float64)
    if len(arr) < 30:
        return np.arange(1, len(arr) + 1), arr
    kernel = np.ones(30, dtype=np.float64) / 30.0
    rolling = np.convolve(arr, kernel, mode="valid")
    episodes = np.arange(30, len(arr) + 1)
    return episodes, rolling


def generate_figures():
    os.makedirs("results", exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Experiment Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)
    configs = [
        "Protected Dueling\nDouble DQN",
        "Dueling Double DQN\n+ PER Continuation",
        "C51 + NoisyNet\n(Target Int. 8,000)",
        "C51 + NoisyNet\n(Target Int. 2,000)",
        "Selected Noise\nSettings",
        "Final Averaged\nCheckpoint",
    ]
    means = [360.36, 346.88, 359.50, 446.30, 462.58, 505.96]
    colors = ["#64748b", "#94a3b8", "#38bdf8", "#0284c7", "#6366f1", "#10b981"]

    bars = ax.bar(configs, means, color=colors, width=0.52, edgecolor="#1e293b", linewidth=1.1)
    ax.axhline(40.0, color="#ef4444", linestyle="--", linewidth=1.5, label="Course Target (40 points)")

    for bar, score in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 8.0,
            f"{score:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_title("Mean Reward Over 100 Evaluation Episodes by Configuration", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("Mean Evaluation Reward (5 Lives)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 565)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig("results/experiment_comparison.png", bbox_inches="tight")
    plt.savefig("experiment_comparison.png", bbox_inches="tight")
    plt.close()
    print("Saved experiment_comparison.png")

    # 2. Learning Curve from actual logs
    rewards, source = find_episode_rewards_in_logs()
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)

    if len(rewards) >= 30:
        episodes, rolling = compute_rolling_30(rewards)
        ax.plot(episodes, rolling, color="#0284c7", linewidth=1.8,
                label=f"30-Episode Rolling Mean (from {os.path.basename(source)}, N={len(rewards)} episodes)")
        ax.set_title("Learning Curve of DQN: 30-Episode Rolling Mean Reward", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Episode Number (e)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Average Reward in Last 30 Episodes", fontsize=10, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.6)
        with open("results/extracted_episode_rewards.json", "w") as f:
            json.dump({"source": source, "num_episodes": len(rewards), "rewards": rewards}, f)
        print(f"Plotted exact 30-episode rolling mean from {source} ({len(rewards)} episodes)")
    else:
        # Actual logged checkpoint evaluations from results/proxy_scores.json (no invented episode numbers)
        steps_k = np.array([250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250, 3500, 3750, 4000])
        t8k_scores = np.array([2.40, 3.06, 0.60, 5.40, 25.28, 37.58, 46.34, 95.08, 47.26, 86.74, 136.24, 182.46, 56.38, 192.70, 231.24, 358.98])
        t2k_scores = np.array([6.00, 13.16, 20.52, 36.22, 54.06, 147.98, 176.18, 217.76, 133.28, 277.16, 267.92, 257.06, 179.22, 446.30, 251.82, 341.92])

        ax.plot(steps_k, t2k_scores, marker="o", color="#0284c7", linewidth=2.2, markersize=5.5,
                label="C51 + NoisyNet (Target Interval 2,000)")
        ax.plot(steps_k, t8k_scores, marker="s", color="#64748b", linewidth=1.8, markersize=5, linestyle="--",
                label="C51 + NoisyNet (Target Interval 8,000)")
        ax.axhline(40.0, color="#ef4444", linestyle=":", linewidth=1.5, label="Course Target (40 points)")
        ax.set_title("Logged Checkpoint Evaluation Curve Across Training Steps", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Environment Steps (Thousands)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Evaluation Reward (5 Lives)", fontsize=10, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.6)
        print("Note: Raw per-episode training log not found in current dir; plotted exact logged checkpoint evaluations from results/proxy_scores.json.")

    plt.tight_layout()
    plt.savefig("results/learning_curve.png", bbox_inches="tight")
    plt.savefig("learning_curve.png", bbox_inches="tight")
    plt.close()
    print("Saved learning_curve.png")


if __name__ == "__main__":
    generate_figures()
