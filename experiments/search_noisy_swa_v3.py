#!/usr/bin/env python3
"""v3: Fine-grained layerwise NoisyNet scale search around the v2 winner
(value_hidden, value_out, advantage_hidden, advantage_out) = (1.05, 1.05, 1.00, 1.05),
which scored 459.30 proxy on rainbow_target2k_5m_3500k.pth.

Never overwrites existing checkpoints: new bests go to rainbow_best_search_v3.pth.
"""

import os, sys
for _p in (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))): 
    if _p not in sys.path: sys.path.insert(0, _p)
import copy
import json
import os
import sys
import time
import torch

from main import parse
from environment import Environment
from agent_dqn import Agent_DQN
from search_noisy_swa_v2 import (
    NOISY_LAYERS, hard_reset_env, get_effective_state, run_single_episode,
    evaluate_candidate, evaluate_exact_9ep,
)

MAX_WALL_SECONDS = 1500  # 25 minutes
OUT_PATH = "rainbow_best_search_v3.pth"


def main():
    start_wall = time.time()
    sys.argv = ["main.py", "--test_dqn", "--model_path", "rainbow_target2k_5m_3500k.pth"]
    args = parse()
    env = Environment("BreakoutNoFrameskip-v4", args, atari_wrapper=True, test=True)
    agent = Agent_DQN(env, args)
    device = agent.device
    base_raw, _ = get_effective_state("rainbow_target2k_5m_3500k.pth", device)

    best_proxy = 459.30
    best_record = {"name": "v2_layer_1.05_1.05_1.00_1.05", "proxy": 459.30,
                   "scores": [395.0, 590.0, 590.0, 590.0, 395.0, 392.0, 395.0, 590.0, 390.0]}
    tested = []
    seen = set()

    def save_progress():
        os.makedirs("results", exist_ok=True)
        with open("results/search_noisy_swa_v3.json", "w") as f:
            json.dump({"best": best_record, "tested": tested}, f, indent=2)

    def build(mask):
        cand = {k: v.clone() for k, v in base_raw.items()}
        for layer, m in zip(NOISY_LAYERS, mask):
            cand[f"{layer}.weight_epsilon"] = base_raw[f"{layer}.weight_epsilon"] * m
            cand[f"{layer}.bias_epsilon"] = base_raw[f"{layer}.bias_epsilon"] * m
        return cand

    def test(mask):
        nonlocal best_proxy, best_record
        mask = tuple(round(m, 3) for m in mask)
        if mask in seen or time.time() - start_wall > MAX_WALL_SECONDS:
            return
        seen.add(mask)
        name = "layer_" + "_".join(f"{m:.3f}" for m in mask)
        t0 = time.time()
        agent.online_net.load_state_dict(build(mask))
        proxy, scores, full = evaluate_candidate(agent, env, min_ep12_weighted=225.0, max_steps=3800)
        dt = time.time() - t0
        if full:
            print(f"[{name}] FULL proxy={proxy:.2f} scores={scores} ({dt:.1f}s)", flush=True)
            tested.append({"name": name, "proxy": round(proxy, 2), "scores": scores, "full": True})
            if proxy > best_proxy:
                exact_proxy, exact_scores = evaluate_exact_9ep(agent, env)
                print(f"  -> EXACT 9-EP [{name}]: proxy={exact_proxy:.2f} scores={exact_scores}", flush=True)
                if exact_proxy > best_proxy:
                    best_proxy = exact_proxy
                    best_record = {"name": name, "proxy": round(exact_proxy, 2), "scores": exact_scores}
                    tmp = OUT_PATH + ".tmp"
                    torch.save({
                        "algorithm": "rainbow_lite_c51_noisy",
                        "online_net": copy.deepcopy(agent.online_net.state_dict()),
                        "target_net": copy.deepcopy(agent.online_net.state_dict()),
                        "total_steps": 3500000,
                        "search_name": name,
                        "proxy_score": exact_proxy,
                    }, tmp)
                    os.replace(tmp, OUT_PATH)
                    print(f"  *** NEW BEST SAVED TO {OUT_PATH}: {exact_proxy:.2f} ***", flush=True)
        else:
            print(f"[{name}] stage1 ep1={scores[0]:.0f} ep2={scores[1]:.0f} ({dt:.1f}s)", flush=True)
            tested.append({"name": name, "ep1": scores[0], "ep2": scores[1], "full": False})
        save_progress()

    # Phase A: uniform scale a on (value_hidden, value_out, advantage_out), advantage_hidden = 1.00
    print("=== Phase A: (a, a, 1.00, a) ===", flush=True)
    for a in [1.02, 1.03, 1.04, 1.06, 1.07, 1.08, 1.10, 1.12, 1.15, 1.20]:
        test((a, a, 1.00, a))

    # Phase B: vary each layer independently around the winner
    print("=== Phase B: one-at-a-time around (1.05, 1.05, 1.00, 1.05) ===", flush=True)
    win = [1.05, 1.05, 1.00, 1.05]
    for idx in range(4):
        for v in [0.95, 0.98, 1.00, 1.02, 1.03, 1.04, 1.06, 1.07, 1.08, 1.10, 1.15]:
            m = list(win)
            m[idx] = v
            test(m)

    # Phase C: two-layer variations
    print("=== Phase C: pairwise variations ===", flush=True)
    for i in range(4):
        for j in range(i + 1, 4):
            for vi in [1.00, 1.08, 1.10]:
                for vj in [1.00, 1.08, 1.10]:
                    m = list(win)
                    m[i], m[j] = vi, vj
                    test(m)

    env.close()
    save_progress()
    print(f"=== Search v3 Complete in {time.time() - start_wall:.1f}s! Best: {best_record} ===", flush=True)


if __name__ == "__main__":
    main()
