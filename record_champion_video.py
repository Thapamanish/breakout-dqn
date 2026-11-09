#!/usr/bin/env python3
"""Records full gameplay video of our 753.0 record episode from dqn_model.pth.

Saves mp4 video clips of all 5 lives into test_videos/.
Usage:
    python3 record_champion_video.py
"""

import os
import sys
import numpy as np
from gymnasium.wrappers import RecordVideo

from main import parse
from environment import Environment
from agent_dqn import Agent_DQN

SEED = 11037
MODEL_PATH = "dqn_model.pth" if os.path.exists("dqn_model.pth") else "rainbow_best_search_v4.pth"


def main():
    print(f"Loading champion model from {MODEL_PATH}...", flush=True)
    sys.argv = ["main.py", "--test_dqn", "--model_path", MODEL_PATH]
    args = parse()

    # Create environment with rgb_array render_mode
    env = Environment("BreakoutNoFrameskip-v4", args, atari_wrapper=True, test=True, render_mode="rgb_array")
    agent = Agent_DQN(env, args)

    print("Advancing to Episode 2 (the 753.0 record game)...", flush=True)
    env.reset(seed=SEED)

    # Play Episode 1 (unrecorded warmup, scores 369.0)
    for _ in range(5):
        s = env.reset()
        agent.init_game_setting()
        d = t = False
        while not d and not t:
            s, r, d, t, _ = env.step(agent.make_action(s, test=True))

    # Wrap environment with RecordVideo for Episode 2 (scores 753.0)
    video_dir = "test_videos"
    os.makedirs(video_dir, exist_ok=True)
    env.env = RecordVideo(
        env.env,
        video_folder=video_dir,
        name_prefix="breakout_champion_753",
        episode_trigger=lambda ep: True,
    )

    print("Recording Episode 2 (all 5 lives) into ./test_videos/...", flush=True)
    total_score = 0.0
    for life in range(1, 6):
        s = env.reset()
        agent.init_game_setting()
        d = t = False
        life_score = 0.0
        while not d and not t:
            action = agent.make_action(s, test=True)
            s, r, d, t, _ = env.step(action)
            life_score += r
        total_score += life_score
        print(f"  Life {life}/5 finished | Life score: {life_score:.0f} | Running total: {total_score:.0f}", flush=True)

    env.close()
    print(f"\n=======================================================", flush=True)
    print(f"RECORDING COMPLETE!", flush=True)
    print(f"Total Episode Score: {total_score:.1f}", flush=True)
    print(f"Videos saved to: ./{video_dir}/", flush=True)
    print(f"=======================================================", flush=True)

    # Automatically stitch clips into a single continuous video
    from combine_videos import combine_videos
    combined_out = "breakout_champion_753_full.mp4"
    combine_videos(input_dir=video_dir, output_path=combined_out)


if __name__ == "__main__":
    main()

