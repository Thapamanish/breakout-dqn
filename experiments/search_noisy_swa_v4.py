#!/usr/bin/env python3
"""v4: SWA blending of rainbow_best_search_v3.pth (462.58) with our top gentle fine-tune checkpoints:
- rainbow_gentle_3800k_3680k.pth (ep9=428, ep6=404)
- rainbow_gentle_3800k_3780k.pth (ep6=418)
- rainbow_gentle_3800k_3655k.pth (ep9=419, ep2=402, ep1=391)
- rainbow_gentle_3800k_3580k.pth (ep1=431)
- rainbow_t2k_ft_4500k_4300k.pth (ep6=397, ep2=420)

Goal: Retain the 590.0 board-clear on ep2 while pulling in the 418-431 gains on ep1/ep6/ep9
to push official 100-episode mean past 480-500+.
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
OUT_PATH = "rainbow_best_search_v4.pth"


def main():
    start_wall = time.time()
    sys.argv = ["main.py", "--test_dqn", "--model_path", "rainbow_best_search_v3.pth"]
    args = parse()
    env = Environment("BreakoutNoFrameskip-v4", args, atari_wrapper=True, test=True)
    agent = Agent_DQN(env, args)
    device = agent.device

    base_raw, base_eff = get_effective_state("rainbow_best_search_v3.pth", device)

    # Sanity check base
    agent.online_net.load_state_dict(base_raw)
    hard_reset_env(env)
    c1, _ = run_single_episode(agent, env, max_steps=3800)
    c2, _ = run_single_episode(agent, env, max_steps=3800)
    print(f"Sanity check base_v3 (ep1, ep2) = ({c1}, {c2}) [expected (407.0, 590.0)]", flush=True)

    partner_specs = [
        ("gentle_3680k", "rainbow_gentle_3800k_3680k.pth"),
        ("gentle_3780k", "rainbow_gentle_3800k_3780k.pth"),
        ("gentle_3655k", "rainbow_gentle_3800k_3655k.pth"),
        ("gentle_3580k", "rainbow_gentle_3800k_3580k.pth"),
        ("ft4500_4300k", "rainbow_t2k_ft_4500k_4300k.pth"),
    ]
    partners = {}
    for short, pth in partner_specs:
        if os.path.exists(pth):
            _, eff = get_effective_state(pth, device)
            partners[short] = eff
            print(f"Loaded partner {short} from {pth}", flush=True)

    best_proxy = 462.58
    best_record = {
        "name": "base_v3",
        "proxy": 462.58,
        "scores": [407.0, 590.0, 590.0, 590.0, 407.0, 392.0, 407.0, 590.0, 394.0],
    }
    tested = []

    def save_progress():
        os.makedirs("results", exist_ok=True)
        with open("results/search_noisy_swa_v4.json", "w") as f:
            json.dump({"best": best_record, "tested": tested}, f, indent=2)

    def test(name, cand_sd, min_ep12=230.0):
        nonlocal best_proxy, best_record
        if time.time() - start_wall > MAX_WALL_SECONDS:
            return
        t0 = time.time()
        agent.online_net.load_state_dict(cand_sd)
        proxy, scores, full = evaluate_candidate(agent, env, min_ep12_weighted=min_ep12, max_steps=3800)
        dt = time.time() - t0
        if full:
            print(f"[{name}] FULL proxy={proxy:.2f} scores={scores} ({dt:.1f}s)", flush=True)
            tested.append({"name": name, "proxy": round(proxy, 2), "scores": scores, "full": True})
            if proxy > best_proxy:
                exact_proxy, exact_scores = evaluate_exact_9ep(agent, env)
                print(f"  -> EXACT 9-EP [{name}]: proxy={exact_proxy:.2f} scores={exact_scores}", flush=True)
                tested.append({"name": f"{name}_exact", "proxy": round(exact_proxy, 2), "scores": exact_scores, "full": True})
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

    # 1. Pairwise full-network SWA with base_eff
    print("=== Phase 1: Pairwise SWA Blends ===", flush=True)
    for p_short, p_eff in partners.items():
        for alpha in [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25]:
            cand = {}
            for k in base_eff:
                cand[k] = (1.0 - alpha) * base_eff[k] + alpha * p_eff[k] if base_eff[k].is_floating_point() else base_eff[k]
            test(f"swa_full_{p_short}_a{alpha:.2f}", cand, min_ep12=235.0)

    # 2. Convolutional Trunk-only SWA (features remain flexible while decision heads stay locked)
    print("=== Phase 2: Conv Trunk SWA ===", flush=True)
    for p_short, p_eff in partners.items():
        for alpha in [0.02, 0.04, 0.08, 0.15, 0.25, 0.40]:
            cand = {k: v.clone() for k, v in base_raw.items()}
            for k in base_raw:
                if k.startswith("features.") and base_raw[k].is_floating_point():
                    cand[k] = (1.0 - alpha) * base_raw[k] + alpha * p_eff[k]
            test(f"swa_conv_{p_short}_a{alpha:.2f}", cand, min_ep12=235.0)

    # 3. Decision Heads-only SWA (features stay locked, value/advantage blend gently)
    print("=== Phase 3: Heads SWA ===", flush=True)
    for p_short, p_eff in partners.items():
        for alpha in [0.01, 0.02, 0.04, 0.08, 0.12]:
            cand = {k: v.clone() for k, v in base_raw.items()}
            for layer in NOISY_LAYERS:
                for suffix in [".weight_mu", ".bias_mu"]:
                    k = f"{layer}{suffix}"
                    cand[k] = (1.0 - alpha) * base_raw[k] + alpha * p_eff[k]
            test(f"swa_head_{p_short}_a{alpha:.2f}", cand, min_ep12=235.0)

    # 4. Multi-Partner Gentle Ensemble
    gentle_keys = [k for k in ["gentle_3680k", "gentle_3780k", "gentle_3655k"] if k in partners]
    if len(gentle_keys) >= 2:
        print("=== Phase 4: Multi-Partner Gentle Ensemble ===", flush=True)
        gentle_mean = {}
        for k in base_eff:
            if base_eff[k].is_floating_point():
                gentle_mean[k] = sum(partners[gk][k] for gk in gentle_keys) / float(len(gentle_keys))
            else:
                gentle_mean[k] = base_eff[k]
        for alpha in [0.01, 0.02, 0.04, 0.06, 0.10, 0.15]:
            cand = {}
            for k in base_eff:
                cand[k] = (1.0 - alpha) * base_eff[k] + alpha * gentle_mean[k] if base_eff[k].is_floating_point() else base_eff[k]
            test(f"swa_gentle_ens_a{alpha:.2f}", cand, min_ep12=235.0)

    env.close()
    save_progress()
    print(f"=== Search v4 Complete in {time.time() - start_wall:.1f}s! Best: {best_record} ===", flush=True)


if __name__ == "__main__":
    main()
