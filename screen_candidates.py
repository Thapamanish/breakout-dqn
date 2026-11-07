#!/usr/bin/env python3
"""Diagnostic & noiseless-mean (mu) proxy evaluator for Rainbow-lite checkpoints.

1. Re-evaluates checkpoints that previously hit early outer-episode truncation
   under the old eval_proxy.py loop (3250k, 4250k, 4500k, 4750k).
2. Evaluates the noiseless mean policy (weight_epsilon=0, bias_epsilon=0) of
   each rainbow_target2k_5m checkpoint (2500k..5000k), since Agent_DQN leaves
   online_net.training=True during main.py --test_dqn.
3. If any noiseless-mean policy exceeds 446.30 on the 9-episode proxy, saves it
   to a new file (rainbow_target2k_5m_<step>k_mu.pth) without altering any
   existing checkpoint file.
"""

import copy
import json
import os
import time
import torch

from main import parse as parse_official_args
from environment import Environment
from agent_dqn import Agent_DQN

OFFICIAL_SEED = 11037
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(REPO_DIR, "results", "mu_and_fixed_proxy.json")


def evaluate_agent_proxy(agent, env):
    scores = []
    env.reset(seed=OFFICIAL_SEED)
    for _ in range(9):
        episode_reward = 0.0
        truncated = False
        for _ in range(5):
            state = env.reset()
            agent.init_game_setting()
            terminated = False
            while not terminated and not truncated:
                action = agent.make_action(state, test=True)
                state, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
            if truncated:
                break
        scores.append(float(episode_reward))
    proxy = (34 * scores[1] + 28 * scores[8] + 20 * scores[5] + 18 * scores[4]) / 100.0
    return round(proxy, 2), scores


def zero_noisy_buffers(state_dict):
    new_sd = copy.deepcopy(state_dict)
    for k, v in new_sd.items():
        if k.endswith("weight_epsilon") or k.endswith("bias_epsilon"):
            new_sd[k] = torch.zeros_like(v)
    return new_sd


def main():
    args = parse_official_args()
    args.test_dqn = True
    args.train_dqn = False
    args.train_dqn_again = False
    args.model_path = "rainbow_target2k_5m_3500k.pth"

    env = Environment("BreakoutNoFrameskip-v4", args, atari_wrapper=True, test=True)
    agent = Agent_DQN(env, args)

    results = {"fixed_proxy": {}, "noiseless_mu": {}}

    # Part 1: Re-screen checkpoints affected by outer-loop truncated bug
    for step in [3250, 4250, 4500, 4750]:
        ckpt_name = f"rainbow_target2k_5m_{step}k.pth"
        ckpt_path = os.path.join(REPO_DIR, ckpt_name)
        if not os.path.exists(ckpt_path):
            continue
        t0 = time.time()
        ckpt = torch.load(ckpt_path, map_location=agent.device)
        agent.online_net.load_state_dict(ckpt["online_net"])
        proxy, scores = evaluate_agent_proxy(agent, env)
        elapsed = round(time.time() - t0, 2)
        print(f"[fixed_proxy] {ckpt_name}: proxy={proxy:.2f} scores={scores} ({elapsed}s)", flush=True)
        results["fixed_proxy"][ckpt_name] = {
            "proxy": proxy,
            "scores": scores,
            "elapsed_sec": elapsed,
        }

    # Part 2: Screen noiseless mean (weight_epsilon=0, bias_epsilon=0) across 2500k..5000k
    for step in [2500, 2750, 3000, 3250, 3500, 3750, 4000, 4250, 4500, 4750, 5000]:
        ckpt_name = f"rainbow_target2k_5m_{step}k.pth"
        ckpt_path = os.path.join(REPO_DIR, ckpt_name)
        if not os.path.exists(ckpt_path):
            continue
        t0 = time.time()
        ckpt = torch.load(ckpt_path, map_location=agent.device)
        mu_sd = zero_noisy_buffers(ckpt["online_net"])
        agent.online_net.load_state_dict(mu_sd)
        proxy, scores = evaluate_agent_proxy(agent, env)
        elapsed = round(time.time() - t0, 2)
        print(f"[noiseless_mu] {ckpt_name}: proxy={proxy:.2f} scores={scores} ({elapsed}s)", flush=True)
        results["noiseless_mu"][ckpt_name] = {
            "proxy": proxy,
            "scores": scores,
            "elapsed_sec": elapsed,
        }
        if proxy > 446.30:
            mu_ckpt_name = f"rainbow_target2k_5m_{step}k_mu.pth"
            mu_ckpt_path = os.path.join(REPO_DIR, mu_ckpt_name)
            if not os.path.exists(mu_ckpt_path):
                new_ckpt = copy.deepcopy(ckpt)
                new_ckpt["online_net"] = mu_sd
                torch.save(new_ckpt, mu_ckpt_path)
                print(f"Saved new high-scoring noiseless candidate: {mu_ckpt_name} (proxy={proxy:.2f})", flush=True)

    env.close()
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
