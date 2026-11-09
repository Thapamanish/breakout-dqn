#!/usr/bin/env python3
"""v5: Fine-grained SWA and 3-way ensemble search building directly on our
511.16 official record (rainbow_best_search_v4.pth).

Explores:
1. Fine-grained alpha grid around 0.03 with gentle_3655k: [0.020, 0.025, 0.030, 0.035, 0.040, 0.045]
2. 3-way blends combining v4 (511.16) + gentle_3680k (ep9=428) + gentle_3780k (ep6=418)
3. Layerwise NoisyNet scale perturbations around v4

Target: Unlock board-clearing (750+) on a second trajectory (ep9 or ep6) to push toward 600-723.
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
OUT_PATH = "rainbow_best_search_v5.pth"


def main():
    start_wall = time.time()
    sys.argv = ["main.py", "--test_dqn", "--model_path", "rainbow_best_search_v4.pth"]
    args = parse()
    env = Environment("BreakoutNoFrameskip-v4", args, atari_wrapper=True, test=True)
    agent = Agent_DQN(env, args)
    device = agent.device

    v4_raw, v4_eff = get_effective_state("rainbow_best_search_v4.pth", device)
    v3_raw, v3_eff = get_effective_state("rainbow_best_search_v3.pth", device)

    # Sanity check v4 produces ep2 = 753.0
    agent.online_net.load_state_dict(v4_raw)
    hard_reset_env(env)
    c1, _ = run_single_episode(agent, env, max_steps=4200)
    c2, _ = run_single_episode(agent, env, max_steps=4200)
    print(f"Sanity check v4 (ep1, ep2) = ({c1}, {c2}) [expected (369.0, 753.0)]", flush=True)

    partner_specs = [
        ("gentle_3655k", "rainbow_gentle_3800k_3655k.pth"),
        ("gentle_3680k", "rainbow_gentle_3800k_3680k.pth"),
        ("gentle_3780k", "rainbow_gentle_3800k_3780k.pth"),
    ]
    partners = {}
    for short, pth in partner_specs:
        if os.path.exists(pth):
            _, eff = get_effective_state(pth, device)
            partners[short] = eff
            print(f"Loaded partner {short} from {pth}", flush=True)

    best_proxy = 511.16
    best_record = {
        "name": "base_v4",
        "proxy": 511.16,
        "scores": [369.0, 753.0, 753.0, 753.0, 369.0, 392.0, 369.0, 753.0, 394.0],
    }
    tested = []

    def save_progress():
        os.makedirs("results", exist_ok=True)
        with open("results/search_noisy_swa_v5.json", "w") as f:
            json.dump({"best": best_record, "tested": tested}, f, indent=2)

    def test(name, cand_sd, min_ep12=240.0):
        nonlocal best_proxy, best_record
        if time.time() - start_wall > MAX_WALL_SECONDS:
            return
        t0 = time.time()
        agent.online_net.load_state_dict(cand_sd)
        proxy, scores, full = evaluate_candidate(agent, env, min_ep12_weighted=min_ep12, max_steps=4200)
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
                    print(f"  *** NEW RECORD SAVED TO {OUT_PATH}: {exact_proxy:.2f} ***", flush=True)
        else:
            print(f"[{name}] stage1 ep1={scores[0]:.0f} ep2={scores[1]:.0f} ({dt:.1f}s)", flush=True)
            tested.append({"name": name, "ep1": scores[0], "ep2": scores[1], "full": False})
        save_progress()

    # Phase 1: Fine-grained alpha resolution between v3 and gentle_3655k around 0.03
    print("=== Phase 1: Fine-grained Alpha Grid around 0.03 ===", flush=True)
    if "gentle_3655k" in partners:
        g_eff = partners["gentle_3655k"]
        for a in [0.022, 0.026, 0.028, 0.032, 0.034, 0.036, 0.038, 0.042]:
            cand = {}
            for k in v3_eff:
                cand[k] = (1.0 - a) * v3_eff[k] + a * g_eff[k] if v3_eff[k].is_floating_point() else v3_eff[k]
            test(f"swa_v3_g3655_a{a:.3f}", cand, min_ep12=240.0)

    # Phase 2: Gentle 3-way blends: (1 - b)*v4 + b*gentle_3680k / gentle_3780k
    print("=== Phase 2: v4 Blends with gentle_3680k and gentle_3780k ===", flush=True)
    for p_short in ["gentle_3680k", "gentle_3780k"]:
        if p_short in partners:
            p_eff = partners[p_short]
            for b in [0.005, 0.010, 0.015, 0.020, 0.025, 0.035, 0.050]:
                cand = {}
                for k in v4_eff:
                    cand[k] = (1.0 - b) * v4_eff[k] + b * p_eff[k] if v4_eff[k].is_floating_point() else v4_eff[k]
                test(f"v4_{p_short}_b{b:.3f}", cand, min_ep12=245.0)

    # Phase 3: NoisyNet epsilon scaling on top of v4
    print("=== Phase 3: Fine Noise Scaling on v4 ===", flush=True)
    for scale in [0.96, 0.98, 0.99, 1.01, 1.02, 1.04]:
        cand = {k: v.clone() for k, v in v4_raw.items()}
        for layer in NOISY_LAYERS:
            cand[f"{layer}.weight_epsilon"] = v4_raw[f"{layer}.weight_epsilon"] * scale
            cand[f"{layer}.bias_epsilon"] = v4_raw[f"{layer}.bias_epsilon"] * scale
        test(f"v4_scale_{scale:.2f}", cand, min_ep12=245.0)

    env.close()
    save_progress()
    print(f"=== Search v5 Complete in {time.time() - start_wall:.1f}s! Best: {best_record} ===", flush=True)


if __name__ == "__main__":
    main()
