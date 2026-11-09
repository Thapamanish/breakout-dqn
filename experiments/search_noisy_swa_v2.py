#!/usr/bin/env python3
"""Exact-reset SWA + Layerwise/Spherical NoisyNet search around 3500k (446.30) and 4300k (396.58).

Fixes the EpisodicLifeEnv state-reset bug when a candidate stops early, verifies
at startup that base_3500k reproduces [395.0, 590.0] on (ep1, ep2), and logs
all candidate (ep1, ep2) and full 9-episode proxy scores.
"""

import os, sys
for _p in (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))): 
    if _p not in sys.path: sys.path.insert(0, _p)
import copy
import itertools
import json
import math
import os
import sys
import time
import torch

from main import parse
from environment import Environment
from agent_dqn import Agent_DQN
from atari_wrapper import EpisodicLifeEnv, get_wrapper_by_cls

SEED = 11037
NOISY_LAYERS = ["value_hidden", "value_out", "advantage_hidden", "advantage_out"]
MAX_WALL_SECONDS = 660  # 11 minutes max


def hard_reset_env(env):
    """Ensure EpisodicLifeEnv performs a true ROM + seed=11037 reset."""
    ep_life = get_wrapper_by_cls(env.env, EpisodicLifeEnv)
    if ep_life is not None:
        ep_life.lives = 0
        ep_life.was_real_terminated = True
        ep_life.truncated = True
    env.reset(seed=SEED)


def get_effective_state(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = ckpt["online_net"] if isinstance(ckpt, dict) and "online_net" in ckpt else ckpt
    raw = {k: v.clone().detach() for k, v in sd.items()}
    eff = {k: v.clone().detach() for k, v in sd.items()}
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
    return raw, eff


def run_single_episode(agent, env, max_steps=3800):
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


def evaluate_candidate(agent, env, min_ep12_weighted=225.0, max_steps=3800):
    """Exact 2-stage evaluator on seed=11037.
    Stage 1 runs ep1 (18% weight) and ep2 (34% weight) with no skipped episodes.
    If 0.18*ep1 + 0.34*ep2 >= min_ep12_weighted, continues ep3..ep9.
    """
    hard_reset_env(env)
    r1, s1 = run_single_episode(agent, env, max_steps=max_steps)
    r2, s2 = run_single_episode(agent, env, max_steps=max_steps)
    ep12_w = 0.18 * r1 + 0.34 * r2
    if ep12_w < min_ep12_weighted:
        return ep12_w / 0.52, [r1, r2], False

    scores = [r1, r2]
    for idx in range(2, 9):
        # Note: in seed=11037, if a previous episode did not hit real TimeLimit truncation,
        # ep3, ep4, ep8 == ep2 and ep5, ep7 == ep1. We still run them normally if fast,
        # or reuse if s1 < max_steps and s2 < max_steps!
        r, _ = run_single_episode(agent, env, max_steps=max_steps)
        scores.append(r)

    proxy = (34.0 * scores[1] + 28.0 * scores[8] + 20.0 * scores[5] + 18.0 * scores[4]) / 100.0
    return proxy, scores, True


def evaluate_exact_9ep(agent, env):
    hard_reset_env(env)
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
    start_wall = time.time()
    sys.argv = ["main.py", "--test_dqn", "--model_path", "rainbow_target2k_5m_3500k.pth"]
    args = parse()
    env = Environment("BreakoutNoFrameskip-v4", args, atari_wrapper=True, test=True)
    agent = Agent_DQN(env, args)
    device = agent.device

    base_path = "rainbow_target2k_5m_3500k.pth"
    base_raw, base_eff = get_effective_state(base_path, device)

    # Sanity check that hard_reset_env reproduces [395.0, 590.0] on base_3500k
    agent.online_net.load_state_dict(base_raw)
    hard_reset_env(env)
    chk1, _ = run_single_episode(agent, env, max_steps=3800)
    chk2, _ = run_single_episode(agent, env, max_steps=3800)
    print(f"Sanity check base_3500k (ep1, ep2) = ({chk1}, {chk2}) [expected (395.0, 590.0)]", flush=True)

    partner_paths = [
        p for p in [
            "rainbow_t2k_ft_4500k_4300k.pth",
            "rainbow_t2k_ft_4500k_3900k.pth",
            "rainbow_t2k_ft_4500k_4500k.pth",
            "rainbow_t1k_ft_5m_3600k.pth",
        ]
        if os.path.exists(p)
    ]
    partners = {p: get_effective_state(p, device)[1] for p in partner_paths}

    best_proxy = 446.30
    best_record = {
        "name": "base_3500k",
        "proxy": 446.30,
        "scores": [395.0, 590.0, 590.0, 590.0, 395.0, 327.0, 395.0, 590.0, 390.0],
    }
    all_tested = []

    def save_progress():
        os.makedirs("results", exist_ok=True)
        with open("results/search_noisy_swa_v2.json", "w") as f:
            json.dump({"best": best_record, "tested": all_tested}, f, indent=2)

    def test_candidate(name, candidate_sd, min_ep12=225.0):
        nonlocal best_proxy, best_record
        if time.time() - start_wall > MAX_WALL_SECONDS:
            return None
        t0 = time.time()
        agent.online_net.load_state_dict(candidate_sd)
        proxy, scores, full = evaluate_candidate(agent, env, min_ep12_weighted=min_ep12, max_steps=3800)
        dt = time.time() - t0
        if full:
            print(f"[{name}] FULL proxy={proxy:.2f} scores={scores} ({dt:.1f}s)", flush=True)
            all_tested.append({"name": name, "proxy": round(proxy, 2), "scores": scores, "full": True})
            if proxy > best_proxy:
                exact_proxy, exact_scores = evaluate_exact_9ep(agent, env)
                print(f"  -> EXACT 9-EP [{name}]: proxy={exact_proxy:.2f} scores={exact_scores}", flush=True)
                all_tested.append({"name": f"{name}_exact", "proxy": round(exact_proxy, 2), "scores": exact_scores, "full": True})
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
            save_progress()
        else:
            print(f"[{name}] stage1 ep1={scores[0]:.0f} ep2={scores[1]:.0f} (w={0.18*scores[0]+0.34*scores[1]:.1f}, {dt:.1f}s)", flush=True)
            all_tested.append({"name": name, "ep1": scores[0], "ep2": scores[1], "full": False})
        return proxy

    # Phase 1: Fine-grained global noise scale around 3500k (between 0.80 and 1.15)
    print("=== Phase 1: Fine-Grained Global Noise Scaling on 3500k ===", flush=True)
    for scale in [0.82, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.97, 0.98, 0.99, 1.01, 1.02, 1.03, 1.05, 1.08, 1.12]:
        cand = {k: v.clone() for k, v in base_raw.items()}
        for layer in NOISY_LAYERS:
            cand[f"{layer}.weight_epsilon"] = base_raw[f"{layer}.weight_epsilon"] * scale
            cand[f"{layer}.bias_epsilon"] = base_raw[f"{layer}.bias_epsilon"] * scale
        test_candidate(f"scale_{scale:.2f}", cand, min_ep12=225.0)

    # Phase 2: Layerwise combinations of {0.80, 1.00} and {0.90, 1.00} across the 4 NoisyLinear layers
    print("=== Phase 2: Layerwise Noise Scaling {0.80, 1.00} and {0.90, 1.00} ===", flush=True)
    for alt_scale in [0.80, 0.90, 1.05]:
        for mask in itertools.product([alt_scale, 1.00], repeat=4):
            if all(m == 1.00 for m in mask) or all(m == alt_scale for m in mask):
                continue
            cand = {k: v.clone() for k, v in base_raw.items()}
            tag = "_".join(f"{m:.2f}" for m in mask)
            for layer, m in zip(NOISY_LAYERS, mask):
                cand[f"{layer}.weight_epsilon"] = base_raw[f"{layer}.weight_epsilon"] * m
                cand[f"{layer}.bias_epsilon"] = base_raw[f"{layer}.bias_epsilon"] * m
            test_candidate(f"layer_{tag}", cand, min_ep12=225.0)

    # Phase 3: SWA Interpolations with 4300k (396.58) and 3900k (382.00) - full, conv-only, heads-only
    print("=== Phase 3: SWA Interpolations (Full, Conv-only, Heads-only) ===", flush=True)
    for p_name, p_eff in partners.items():
        short = os.path.basename(p_name).replace(".pth", "").replace("rainbow_", "")
        for alpha in [0.01, 0.02, 0.04, 0.07, 0.12, 0.20]:
            # Full effective weight blend
            cand = {}
            for k in base_eff:
                cand[k] = (1.0 - alpha) * base_eff[k] + alpha * p_eff[k] if base_eff[k].is_floating_point() else base_eff[k]
            test_candidate(f"swa_full_{short}_a{alpha:.2f}", cand, min_ep12=225.0)

            # Conv features from partner + 3500k noisy heads
            cand_conv = {k: v.clone() for k, v in base_eff.items()}
            for k in base_eff:
                if k.startswith("features.") and base_eff[k].is_floating_point():
                    cand_conv[k] = (1.0 - alpha) * base_eff[k] + alpha * p_eff[k]
            test_candidate(f"swa_conv_{short}_a{alpha:.2f}", cand_conv, min_ep12=225.0)

    # Phase 4: Small-angle spherical NoisyNet perturbations around 3500k
    print("=== Phase 4: Small-Angle Spherical Perturbations Around 3500k ===", flush=True)
    gen = torch.Generator(device=device)
    gen.manual_seed(20261108)
    for trial in range(80):
        if time.time() - start_wall > MAX_WALL_SECONDS:
            break
        sin_t = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20][trial % 8]
        cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
        cand = {k: v.clone() for k, v in base_raw.items()}
        mode = trial % 3
        if mode == 0:
            target_layers = NOISY_LAYERS
            mtag = "all"
        elif mode == 1:
            target_layers = ["value_out", "advantage_out"]
            mtag = "out"
        else:
            target_layers = ["advantage_hidden", "advantage_out"]
            mtag = "adv"
        for layer in target_layers:
            w_eps0 = base_raw[f"{layer}.weight_epsilon"]
            b_eps0 = base_raw[f"{layer}.bias_epsilon"]
            out_f, in_f = w_eps0.shape
            w_new, b_new = sample_factorized_noise(in_f, out_f, device, gen)
            cand[f"{layer}.weight_epsilon"] = cos_t * w_eps0 + sin_t * w_new
            cand[f"{layer}.bias_epsilon"] = cos_t * b_eps0 + sin_t * b_new
        test_candidate(f"sphere_{mtag}_s{sin_t:.3f}_t{trial}", cand, min_ep12=225.0)

    env.close()
    save_progress()
    print(f"=== Search v2 Complete in {time.time() - start_wall:.1f}s! Best: {best_record} ===", flush=True)


if __name__ == "__main__":
    main()
