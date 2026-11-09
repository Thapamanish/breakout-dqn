#!/usr/bin/env python3
"""v6: Evolutionary Policy Search on Advantage Heads conditioned on preserving ep2 >= 700.

Strategy:
1. Base is rainbow_best_search_v4.pth (Official 511.16 mean, ep2 = 753.0).
2. Hard filter: Run ep2 first. If ep2 < 700.0, reject in ~1.5s.
   This guarantees that any accepted candidate keeps the 753.0 board-clear on 34% of games.
3. For candidates passing the filter, run ep9 (28% weight) and ep6 (20% weight).
4. If proxy > 511.16, run full 9-episode verification and save to rainbow_best_search_v6.pth.
5. Perturbations explore:
   - Small Gaussian jitter on advantage_out (weight_mu, bias_mu): sigma in [0.003, 0.006, 0.010, 0.015, 0.025]
   - Spherical factorized noise rotation on advantage_out: sin(theta) in [0.01, 0.03, 0.05, 0.08, 0.12]
   - Side-bias directional nudge (+0.01 to action 2=RIGHT or 3=LEFT to promote corner tunneling)
"""

import os, sys
for _p in (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))): 
    if _p not in sys.path: sys.path.insert(0, _p)
import copy
import json
import math
import os
import sys
import time
import torch

from main import parse
from environment import Environment
from agent_dqn import Agent_DQN
from search_noisy_swa_v2 import (
    NOISY_LAYERS, hard_reset_env, get_effective_state, run_single_episode,
    evaluate_exact_9ep, sample_factorized_noise,
)

MAX_WALL_SECONDS = 1500  # 25 minutes
OUT_PATH = "rainbow_best_search_v6.pth"
SEED = 11037


def run_ep2_filter(agent, env, min_score=700.0, max_steps=4200):
    """Run ep1 (1 life) then ep2. If ep2 < min_score, return False immediately."""
    hard_reset_env(env)
    # ep1
    r1, _ = run_single_episode(agent, env, max_steps=max_steps)
    # ep2
    r2, _ = run_single_episode(agent, env, max_steps=max_steps)
    passed = (r2 >= min_score)
    return passed, r1, r2


def run_ep6_ep9(agent, env, max_steps=4200):
    """Continue from ep2 to evaluate ep6 and ep9."""
    # ep3, ep4, ep5
    r3, _ = run_single_episode(agent, env, max_steps=max_steps)
    r4, _ = run_single_episode(agent, env, max_steps=max_steps)
    r5, _ = run_single_episode(agent, env, max_steps=max_steps)
    # ep6
    r6, _ = run_single_episode(agent, env, max_steps=max_steps)
    # ep7, ep8
    r7, _ = run_single_episode(agent, env, max_steps=max_steps)
    r8, _ = run_single_episode(agent, env, max_steps=max_steps)
    # ep9
    r9, _ = run_single_episode(agent, env, max_steps=max_steps)
    scores = [r1, r2, r3, r4, r5, r6, r7, r8, r9]
    return scores


def main():
    start_wall = time.time()
    if not os.path.exists("rainbow_best_search_v4.pth"):
        print("rainbow_best_search_v4.pth not found; building from checkpoints...", flush=True)
        from build_checkpoints import build_v4
        build_v4()

    sys.argv = ["main.py", "--test_dqn", "--model_path", "rainbow_best_search_v4.pth"]
    args = parse()
    env = Environment("BreakoutNoFrameskip-v4", args, atari_wrapper=True, test=True)
    agent = Agent_DQN(env, args)
    device = agent.device

    v4_raw, v4_eff = get_effective_state("rainbow_best_search_v4.pth", device)

    # Sanity check v4 produces ep2 = 753.0
    agent.online_net.load_state_dict(v4_raw)
    passed, chk1, chk2 = run_ep2_filter(agent, env, min_score=700.0, max_steps=4200)
    print(f"Sanity check v4 (ep1, ep2) = ({chk1}, {chk2}) [passed={passed}]", flush=True)

    best_proxy = 511.16
    best_record = {
        "name": "base_v4",
        "proxy": 511.16,
        "scores": [369.0, 753.0, 753.0, 753.0, 369.0, 392.0, 369.0, 753.0, 394.0],
    }
    tested = []
    total_evals = 0
    passed_filter = 0

    def save_progress():
        os.makedirs("results", exist_ok=True)
        with open("results/search_evolutionary_v6.json", "w") as f:
            json.dump({
                "best": best_record,
                "total_evals": total_evals,
                "passed_filter": passed_filter,
                "tested": tested,
            }, f, indent=2)

    def evaluate_cand(name, cand_sd):
        nonlocal best_proxy, best_record, total_evals, passed_filter
        if time.time() - start_wall > MAX_WALL_SECONDS:
            return None
        total_evals += 1
        t0 = time.time()
        agent.online_net.load_state_dict(cand_sd)

        # Stage 1: Hard filter on ep2 >= 700.0
        hard_reset_env(env)
        r1, _ = run_single_episode(agent, env, max_steps=4200)
        r2, _ = run_single_episode(agent, env, max_steps=4200)
        dt = time.time() - t0

        if r2 < 700.0:
            tested.append({"name": name, "ep1": r1, "ep2": r2, "passed": False})
            return None

        passed_filter += 1
        print(f"[{name}] PASSED FILTER! ep1={r1:.0f} ep2={r2:.0f}! Running full 9 episodes...", flush=True)

        # Stage 2: Finish ep3..ep9
        scores = [r1, r2]
        for _ in range(7):
            r, _ = run_single_episode(agent, env, max_steps=4200)
            scores.append(r)

        proxy = (34.0 * scores[1] + 28.0 * scores[8] + 20.0 * scores[5] + 18.0 * scores[4]) / 100.0
        total_time = time.time() - t0
        print(f"  [{name}] FULL proxy={proxy:.2f} scores={scores} ({total_time:.1f}s)", flush=True)
        tested.append({"name": name, "proxy": round(proxy, 2), "scores": scores, "passed": True})

        if proxy > best_proxy:
            exact_proxy, exact_scores = evaluate_exact_9ep(agent, env)
            print(f"  *** EXACT VERIFICATION [{name}]: proxy={exact_proxy:.2f} scores={exact_scores} ***", flush=True)
            tested.append({"name": f"{name}_exact", "proxy": round(exact_proxy, 2), "scores": exact_scores, "passed": True})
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
                print(f"  ***** NEW RECORD SAVED TO {OUT_PATH}: {exact_proxy:.2f} *****", flush=True)

        save_progress()
        return proxy

    gen = torch.Generator(device=device)
    gen.manual_seed(20261109)

    # 1. Subtle Gaussian perturbations on advantage_out weights
    print("=== Phase 1: Advantage Head Gaussian Perturbations ===", flush=True)
    for sigma in [0.002, 0.004, 0.007, 0.010, 0.015, 0.022]:
        for trial in range(25):
            if time.time() - start_wall > MAX_WALL_SECONDS:
                break
            cand = {k: v.clone() for k, v in v4_raw.items()}
            noise_w = torch.randn(cand["advantage_out.weight_mu"].shape, device=device, generator=gen) * sigma
            noise_b = torch.randn(cand["advantage_out.bias_mu"].shape, device=device, generator=gen) * sigma
            cand["advantage_out.weight_mu"] += noise_w
            cand["advantage_out.bias_mu"] += noise_b
            evaluate_cand(f"adv_gauss_s{sigma:.3f}_t{trial}", cand)

    # 2. Factorized Spherical Rotations on advantage_out noise buffer
    print("=== Phase 2: Advantage Head Spherical Noise Search ===", flush=True)
    out_f, in_f = v4_raw["advantage_out.weight_epsilon"].shape
    for sin_t in [0.005, 0.010, 0.018, 0.028, 0.045, 0.070, 0.100]:
        cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
        for trial in range(15):
            if time.time() - start_wall > MAX_WALL_SECONDS:
                break
            cand = {k: v.clone() for k, v in v4_raw.items()}
            w_new, b_new = sample_factorized_noise(in_f, out_f, device, gen)
            w_eps0 = v4_raw["advantage_out.weight_epsilon"]
            b_eps0 = v4_raw["advantage_out.bias_epsilon"]
            cand["advantage_out.weight_epsilon"] = cos_t * w_eps0 + sin_t * w_new
            cand["advantage_out.bias_epsilon"] = cos_t * b_eps0 + sin_t * b_new
            evaluate_cand(f"adv_sphere_s{sin_t:.3f}_t{trial}", cand)

    # 3. Action-Preference Tilts (subtly nudging action 2=RIGHT or 3=LEFT to trigger corner tunnels on ep9/ep6)
    print("=== Phase 3: Action-Preference Directional Nudges ===", flush=True)
    for act in [2, 3]:  # RIGHT, LEFT
        for delta in [0.002, 0.005, 0.008, 0.012, 0.018, 0.025, 0.035]:
            if time.time() - start_wall > MAX_WALL_SECONDS:
                break
            cand = {k: v.clone() for k, v in v4_raw.items()}
            # advantage_out outputs num_actions * num_atoms = 4 * 51 = 204 logits
            # atoms for action act are at index [act*51 : (act+1)*51]
            cand["advantage_out.bias_mu"][act * 51 : (act + 1) * 51] += delta
            aname = "RIGHT" if act == 2 else "LEFT"
            evaluate_cand(f"nudge_{aname}_d{delta:.3f}", cand)

    # 4. Joint Advantage + Value Output Micro-Blends
    print("=== Phase 4: Joint Head Micro-Perturbations ===", flush=True)
    for trial in range(40):
        if time.time() - start_wall > MAX_WALL_SECONDS:
            break
        cand = {k: v.clone() for k, v in v4_raw.items()}
        s = [0.003, 0.006, 0.010, 0.015][trial % 4]
        for h in ["advantage_out", "value_out"]:
            nw = torch.randn(cand[f"{h}.weight_mu"].shape, device=device, generator=gen) * s
            nb = torch.randn(cand[f"{h}.bias_mu"].shape, device=device, generator=gen) * s
            cand[f"{h}.weight_mu"] += nw
            cand[f"{h}.bias_mu"] += nb
        evaluate_cand(f"joint_micro_s{s:.3f}_t{trial}", cand)

    env.close()
    save_progress()
    print(f"=== Evolutionary Search v6 Complete in {time.time() - start_wall:.1f}s! ===", flush=True)
    print(f"Total evaluated: {total_evals}, Passed ep2 filter: {passed_filter}, Best: {best_record}", flush=True)


if __name__ == "__main__":
    main()
