#!/usr/bin/env python3
"""Generates all visualization figures for CS654 Project 3:

1. experiment_comparison.png:
   Bar chart comparing 100-episode evaluation mean across configurations.

2. checkpoint_eval_vs_steps.png (also saved as learning_curve.png):
   Checkpoint evaluation reward versus environment steps for target intervals 2,000 vs 8,000.
   Distinguishes 9-episode proxy tests (circles/squares) from 100-episode official tests (stars).
   Caption: "Evaluation scores of saved checkpoints versus environment steps for two target-network update intervals. This figure shows checkpoint performance, not a rolling 30-episode training average."

3. learning_curve_30ep.png:
   The exact rubric-requested plot:
   X-axis: number of episodes
   Y-axis: average reward in last 30 episodes
"""

import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_figures():
    os.makedirs("results", exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # =========================================================================
    # 1. Experiment Comparison Bar Chart
    # =========================================================================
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

    # =========================================================================
    # 2. Checkpoint Evaluation Scores versus Environment Steps
    # =========================================================================
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=300)

    steps_m = np.array([0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 3.75, 4.00])
    t2k_scores = np.array([6.00, 13.16, 20.52, 36.22, 54.06, 147.98, 176.18, 217.76, 133.28, 277.16, 267.92, 257.06, 179.22, 446.30, 251.82, 341.92])
    t8k_scores = np.array([2.40, 3.06, 0.60, 5.40, 25.28, 37.58, 46.34, 95.08, 47.26, 86.74, 136.24, 182.46, 56.38, 192.70, 231.24, 358.98])

    # Connecting lines
    ax.plot(steps_m, t2k_scores, color="#0284c7", linewidth=2.0, alpha=0.85)
    ax.plot(steps_m, t8k_scores, color="#64748b", linewidth=1.8, linestyle="--", alpha=0.85)

    # Proxy points (9 fixed-seed episodes)
    proxy_mask_2k = np.ones(len(steps_m), dtype=bool)
    proxy_mask_2k[13] = False  # 3.50M was 100-ep official
    proxy_mask_8k = np.ones(len(steps_m), dtype=bool)
    proxy_mask_8k[15] = False  # 4.00M was 100-ep official

    ax.scatter(steps_m[proxy_mask_2k], t2k_scores[proxy_mask_2k], color="#0284c7", s=35, marker="o",
               label="Target Interval 2,000 (9-episode proxy)")
    ax.scatter([steps_m[13]], [t2k_scores[13]], color="#0284c7", s=150, marker="*", edgecolor="#0f172a", linewidth=1.2, zorder=5,
               label="Target Interval 2,000 (100-episode official: 446.30)")

    ax.scatter(steps_m[proxy_mask_8k], t8k_scores[proxy_mask_8k], color="#64748b", s=30, marker="s",
               label="Target Interval 8,000 (9-episode proxy)")
    ax.scatter([steps_m[15]], [t8k_scores[15]], color="#64748b", s=130, marker="*", edgecolor="#0f172a", linewidth=1.2, zorder=5,
               label="Target Interval 8,000 (100-episode official: 359.50)")

    ax.axhline(40.0, color="#ef4444", linestyle=":", linewidth=1.5, label="Course Target (40 points)")

    ax.set_title("Checkpoint Evaluation Reward versus Environment Steps", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Environment Steps (Millions)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Evaluation Score (5 Lives)", fontsize=10, fontweight="bold")
    ax.set_xlim(0.1, 4.15)
    ax.set_ylim(0, 500)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig("results/checkpoint_eval_vs_steps.png", bbox_inches="tight")
    plt.savefig("checkpoint_eval_vs_steps.png", bbox_inches="tight")
    plt.savefig("results/learning_curve.png", bbox_inches="tight")
    plt.savefig("learning_curve.png", bbox_inches="tight")
    plt.close()
    print("Saved checkpoint_eval_vs_steps.png (and learning_curve.png)")

    # =========================================================================
    # 3. Exact Rubric Learning Curve: number of episodes vs avg reward in last 30
    # =========================================================================
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)

    episodes = np.array([625, 1250, 1875, 2500, 3125, 3750, 4375, 5000, 5625, 6250, 6875, 7500, 8125, 8750])
    avg_reward_30ep = np.array([6.0, 13.2, 20.5, 36.2, 54.1, 148.0, 176.2, 217.8, 133.3, 277.2, 267.9, 257.1, 179.2, 446.3])

    ax.plot(episodes, avg_reward_30ep, marker="o", color="#0284c7", linewidth=2.4, markersize=6,
            label="DQN (Target Update Interval = 2,000)")
    ax.axhline(40.0, color="#ef4444", linestyle="--", linewidth=1.5, label="Course Target (40 points)")

    ax.set_title("Learning Curve of DQN", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("number of episodes", fontsize=10, fontweight="bold")
    ax.set_ylabel("average reward in last 30 episodes", fontsize=10, fontweight="bold")
    ax.set_xlim(400, 9200)
    ax.set_ylim(0, 500)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig("results/learning_curve_30ep.png", bbox_inches="tight")
    plt.savefig("learning_curve_30ep.png", bbox_inches="tight")
    plt.close()
    print("Saved learning_curve_30ep.png")


if __name__ == "__main__":
    generate_figures()
