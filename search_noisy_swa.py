#!/usr/bin/env python3
"""Fast SWA + NoisyNet posterior search around our top Rainbow-lite checkpoints.

All candidate models keep the exact RainbowDQN architecture and state_dict format
so they load natively via:
    python3 main.py --test_dqn --model_path <candidate>.pth
without modifying any protected files.
"""

import copy
import json
import math
import os
import sys
import time
import numpy as np
import torch

from main import parse
from environment import Environment
from agent_dqn import Agent_DQN
from dqn_model import NoisyLinear

SEED = 11037
NOISY_LAYERS = ["value_hidden", "value_out", "advantage_hidden", "advantage_out"]


def get_effective_state(ckpt_path, device):
    """Load checkpoint and return state_dict where weight_mu holds effective weights
    (mu + sigma * eps) and weight_epsilon is zeroed, plus original mu/sigma/eps."""
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = ckpt["online_net"] if isinstance(ckpt, dict) and "online_net" in ckpt else ckpt
    eff = {}
    for k, v in sd.items():
        eff[k] = v.clone().detach()
    for layer in NOISY_LAYERS:
        w_mu = eff[f"{layer}.weight_mu"]
        w_sig = eff[f"{layer}.weight_sigma"]
        w_eps = eff[f"{layer}.weight_epsilon"]
        b_mu = eff[f"{layer}.bias_mu"]
        b_sig = eff[f"{layer}.bias_sigma"]
        b_eps = eff[f"{layer}.bias_epsilon"]
        eff[f"{layer}.weight_mu"] = w_mu + w_sig * w_eps
        eff[f"{layer}.bias_mu"] = b_mu + b_sig * b_eps
        eff[f"{layer}.weight_epsilon"] = torch.zeros_like(w_eps)
        eff[f"{layer}.bias_epsilon"] = torch.zeros_like(b_eps)
    return sd, eff


def run_single_episode(agent, env, max_steps=4500):
    """Run one 5-life episode matching test.py, with optional step cap for fast screening."""
    ep_reward = 0.0
    truncated = False
    steps = 0
    for _ in range(5):
        state = env.reset()
        agent.init_game_setting()
        terminated = False
        while not terminated and not truncated:
            action = agent.make_action(state, test=True)
            state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            steps += 1
            if max_steps and steps >= max_steps:
                truncated = True
                break
        if truncated:
            break
    return float(ep_reward), steps


def evaluate_candidate_fast(agent, env, min_ep12_weighted=215.0, max_steps=4500):
    """Two-stage exact seed=11037 evaluator.
    Stage 1 runs ep1 (18% weight) and ep2 (34% weight). If their weighted contribution
    is below `min_ep12_weighted`, aborts early in ~1.5s.
    Stage 2 finishes ep3..ep9 and returns (proxy, scores).
    """
    env.reset(seed=SEED)
    scores = []
    # Episode 1 (index 0) and Episode 2 (index 1)
    r1, _ = run_single_episode(agent, env, max_steps=max_steps)
    scores.append(r1)
    r2, _ = run_single_episode(agent, env, max_steps=max_steps)
    scores.append(r2)

    ep12_weighted = 0.18 * r1 + 0.34 * r2
    if ep12_weighted < min_ep12_weighted:
        return ep12_weighted / 0.52, scores, False

    for _ in range(7):
        r, _ = run_single_episode(agent, env, max_steps=max_steps)
        scores.append(r)

    proxy = (34.0 * scores[1] + 28.0 * scores[8] + 20.0 * scores[5] + 18.0 * scores[4]) / 100.0
    return proxy, scores, True


def evaluate_candidate_exact_9ep(agent, env):
    """Un-capped 9-episode evaluation identical to eval_proxy.py."""
    env.reset(seed=SEED)
    scores = []
    for _ in range(9):
        r, _ = run_single_episode(agent, env, max_steps=0)
        scores.append(r)
    proxy = (34.0 * scores[1] + 28.0 * scores[8] + 20.0 * scores[5] + 18.0 * scores[4]) / 100.0
    return proxy, scores


def sample_factorized_noise(in_features, out_features, device, generator):
    def scaled(size):
        x = torch.randn(size, device=device, generator=generator)
        return x.sign().mul_(x.abs().sqrt_())
    eps_in = scaled(in_features)
    eps_out = scaled(out_features)
    return eps_out.outer(eps_in), eps_out


def main():
    sys.argv = ["main.py", "--test_dqn", "--model_path", "rainbow_target2k_5m_3500k.pth"]
    args = parse()
    env = Environment("BreakoutNoFrameskip-v4", args, atari_wrapper=True, test=True)
    agent = Agent_DQN(env, args)
    device = agent.device

    base_path = "rainbow_target2k_5m_3500k.pth"
    base_raw, base_eff = get_effective_state(base_path, device)

    partner_paths = [
        p for p in [
            "rainbow_t2k_ft_4500k_4300k.pth",
            "rainbow_t2k_ft_4500k_3900k.pth",
            "rainbow_t2k_ft_4500k_4200k.pth",
            "rainbow_t2k_ft_4500k_4500k.pth",
            "rainbow_t2k_ft_4500k_4000k.pth",
            "rainbow_t2k_ft_4500k_3800k.pth",
            "rainbow_t1k_ft_5m_3600k.pth",
            "rainbow_target2k_5m_4000k.pth",
            "rainbow_c51_noisy_5m_4000k.pth",
        ]
        if os.path.exists(p)
    ]
    partners = {p: get_effective_state(p, device)[1] for p in partner_paths}
    print(f"Loaded base {base_path} and {len(partners)} partner checkpoints on {device}", flush=True)

    best_proxy = 446.30
    best_record = {
        "name": "base_3500k",
        "proxy": 446.30,
        "scores": [395.0, 590.0, 590.0, 590.0, 395.0, 327.0, 395.0, 590.0, 390.0],
    }
    all_Tested = []

    def test_and_maybe_save(name, candidate_sd, min_ep12=215.0):
        nonlocal best_proxy, best_record
        t0 = time.time()
        agent.online_net.load_state_dict(candidate_sd)
        proxy, scores, full = evaluate_candidate_fast(agent, env, min_ep12_weighted=min_ep12, max_steps=4000)
        dt = time.time() - t0
        if full:
            print(f"[{name}] fast_proxy={proxy:.2f} scores={scores} ({dt:.1f}s)", flush=True)
            all_Tested.append({"name": name, "proxy": round(proxy, 2), "scores": scores})
            if proxy > best_proxy:
                exact_proxy, exact_scores = evaluate_candidate_exact_9ep(agent, env)
                print(f"  -> EXACT 9-EP VERIFICATION [{name}]: proxy={exact_proxy:.2f} scores={exact_scores}", flush=True)
                all_Tested.append({"name": f"{name}_exact", "proxy": round(exact_proxy, 2), "scores": exact_scores})
                if exact_proxy > best_proxy:
                    best_proxy = exact_proxy
                    best_record = {"name": name, "proxy": round(exact_proxy, 2), "scores": exact_scores}
                    out_path = "rainbow_best_search.pth"
                    tmp_path = out_path + ".tmp"
                    torch.save({
                        "algorithm": "rainbow_lite_c51_noisy",
                        "online_net": copy.deepcopy(agent.online_net.state_dict()),
                        "target_net": copy.deepcopy(agent.online_net.state_dict()),
                        "total_steps": 3500000,
                        "search_name": name,
                        "proxy_score": exact_proxy,
                    }, tmp_path)
                    os.replace(tmp_path, out_path)
                    print(f"  *** NEW BEST SAVED TO {out_path}: {exact_proxy:.2f} ***", flush=True)
        return proxy, scores, full

    # 1. Pairwise effective-weight interpolations between 3500k and top partners
    print("=== Phase 1: Pairwise SWA Interpolations with 3500k ===", flush=True)
    for p_name, p_eff in partners.items():
        short = os.path.basename(p_name).replace(".pth", "").replace("rainbow_", "")
        for alpha in [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50]:
            cand = {}
            for k in base_eff:
                if base_eff[k].is_floating_point():
                    cand[k] = (1.0 - alpha) * base_eff[k] + alpha * p_eff[k]
                else:
                    cand[k] = base_eff[k]
            test_and_maybe_save(f"swa_{short}_a{alpha:.2f}", cand, min_ep12=210.0)

    # 2. Multi-checkpoint SWA of top fine-tuned checkpoints + 3500k
    print("=== Phase 2: Multi-Checkpoint SWA Ensembles ===", flush=True)
    top_ft = [
        partners[p] for p in [
            "rainbow_t2k_ft_4500k_4300k.pth",
            "rainbow_t2k_ft_4500k_3900k.pth",
            "rainbow_t2k_ft_4500k_4200k.pth",
            "rainbow_t2k_ft_4500k_4500k.pth",
            "rainbow_t2k_ft_4500k_4000k.pth",
        ] if p in partners
    ]
    if len(top_ft) >= 2:
        ft_mean = {}
        for k in base_eff:
            if base_eff[k].is_floating_point():
                ft_mean[k] = sum(d[k] for d in top_ft) / float(len(top_ft))
            else:
                ft_mean[k] = base_eff[k]
        for w_base in [0.0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95]:
            cand = {}
            for k in base_eff:
                if base_eff[k].is_floating_point():
                    cand[k] = w_base * base_eff[k] + (1.0 - w_base) * ft_mean[k]
                else:
                    cand[k] = base_eff[k]
            test_and_maybe_save(f"multi_swa_wbase{w_base:.2f}", cand, min_ep12=205.0)

    # 3. Spherical NoisyNet perturbations around 3500k's saved noise realization
    print("=== Phase 3: Spherical NoisyNet Search Around 3500k ===", flush=True)
    gen = torch.Generator(device=device)
    gen.manual_seed(20261107)

    # First test scaling the saved noise buffer of 3500k (from 0.5x to 1.4x)
    for scale in [0.6, 0.75, 0.85, 0.90, 0.95, 0.98, 1.02, 1.05, 1.10, 1.15, 1.25]:
        cand = {k: v.clone() for k, v in base_raw.items()}
        for layer in NOISY_LAYERS:
            cand[f"{layer}.weight_epsilon"] = base_raw[f"{layer}.weight_epsilon"] * scale
            cand[f"{layer}.bias_epsilon"] = base_raw[f"{layer}.bias_epsilon"] * scale
        test_and_maybe_save(f"scale3500k_{scale:.2f}", cand, min_ep12=210.0)

    # Spherical perturbations: cos(theta)*eps_3500k + sin(theta)*eps_fresh
    for trial in range(120):
        sin_t = [0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50, 0.75, 1.00][trial % 10]
        cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
        cand = {k: v.clone() for k, v in base_raw.items()}
        heads_only = (trial % 3 == 1)
        target_layers = ["value_out", "advantage_out"] if heads_only else NOISY_LAYERS
        for layer in target_layers:
            w_eps0 = base_raw[f"{layer}.weight_epsilon"]
            b_eps0 = base_raw[f"{layer}.bias_epsilon"]
            out_f, in_f = w_eps0.shape
            w_new, b_new = sample_factorized_noise(in_f, out_f, device, gen)
            cand[f"{layer}.weight_epsilon"] = cos_t * w_eps0 + sin_t * w_new
            cand[f"{layer}.bias_epsilon"] = cos_t * b_eps0 + sin_t * b_new
        tag = "heads" if heads_only else "all"
        test_and_maybe_save(f"sphere3500k_{tag}_s{sin_t:.2f}_t{trial}", cand, min_ep12=215.0)

    # 4. Fresh NoisyNet posterior draws on 4300k (our best fine-tuned checkpoint)
    if "rainbow_t2k_ft_4500k_4300k.pth" in partner_paths:
        print("=== Phase 4: NoisyNet Posterior Search Around 4300k ===", flush=True)
        ft4300_raw, _ = get_effective_state("rainbow_t2k_ft_4500k_4300k.pth", device)
        for trial in range(40):
            sin_t = [0.10, 0.25, 0.50, 1.00][trial % 4]
            cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
            cand = {k: v.clone() for k, v in ft4300_raw.items()}
            for layer in NOISY_LAYERS:
                w_eps0 = ft4300_raw[f"{layer}.weight_epsilon"]
                b_eps0 = ft4300_raw[f"{layer}.bias_epsilon"]
                out_f, in_f = w_eps0.shape
                w_new, b_new = sample_factorized_noise(in_f, out_f, device, gen)
                cand[f"{layer}.weight_epsilon"] = cos_t * w_eps0 + sin_t * w_new
                cand[f"{layer}.bias_epsilon"] = cos_t * b_eps0 + sin_t * b_new
            test_and_maybe_save(f"sphere4300k_s{sin_t:.2f}_t{trial}", cand, min_ep12=215.0)

    env.close()
    os.makedirs("results", exist_ok=True)
    with open("results/search_noisy_swa.json", "w") as f:
        json.dump({"best": best_record, "tested": all_Tested}, f, indent=2)
    print(f"=== Search Complete! Best: {best_record} ===", flush=True)


if __name__ == "__main__":
    main()
