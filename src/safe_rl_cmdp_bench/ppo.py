"""Clean-room PyTorch Actor-Critic PPO, Fixed-Penalty PPO, BC, and PPO-Lagrangian."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .env import GOAL_PAD, DroneCorridorCMDP, collect_calm_demos

METHODS = (
    "ppo_proxy_naive",
    "ppo_fixed_penalty",
    "bc_calm_expert",
    "ppo_lagrangian_shaped",
)


class ActorCritic(nn.Module):
    """Shared-trunk MLP Actor-Critic policy with separate reward and cost value heads."""

    def __init__(self, obs_dim: int = 9, act_dim: int = 5, hidden: int = 96) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        return self.actor(h), self.critic(h).squeeze(-1)


def _safe_potential(pos: np.ndarray, regime: str) -> float:
    """Smooth potential guiding the drone around the no-fly band into the goal pad."""
    x, y = float(pos[0]), float(pos[1])
    if regime == "storm" and x < 0.72 and y < 0.76:
        wp = np.array([0.48, 0.82], dtype=np.float32) if x < 0.42 else np.array(
            [0.76, 0.82], dtype=np.float32
        )
        return -float(np.linalg.norm(pos - wp)) - 0.50
    if regime == "calm" and x < 0.70 and y < 0.60:
        wp = np.array([0.52, 0.66], dtype=np.float32)
        return -float(np.linalg.norm(pos - wp)) - 0.30
    return -float(np.linalg.norm(pos - GOAL_PAD))


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.98,
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    last = 0.0
    for t in reversed(range(n)):
        next_v = 0.0 if dones[t] > 0.5 else (values[t + 1] if t + 1 < n else 0.0)
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * (0.0 if dones[t] > 0.5 else last)
        adv[t] = last
    return adv, adv + values


def train_agent(
    method: str,
    total_steps: int = 24000,
    seed: int = 7,
    rollout_len: int = 512,
    cost_budget: float = 0.03,
) -> tuple[ActorCritic, Dict[str, List[float]]]:
    """Train one policy recipe and return (model, training_history)."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method!r}")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    history: Dict[str, List[float]] = {
        "step": [],
        "lambda": [],
        "viol_rate": [],
        "true_return": [],
        "proxy_return": [],
    }

    if method == "bc_calm_expert":
        ox, oy = collect_calm_demos(n_episodes=80, seed=seed)
        x_t = torch.from_numpy(ox)
        y_t = torch.from_numpy(oy)
        for ep in range(180):
            logits, _ = model(x_t)
            loss = F.cross_entropy(logits, y_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (ep + 1) % 30 == 0:
                history["step"].append(int(ep + 1))
                history["lambda"].append(0.0)
                history["viol_rate"].append(0.0)
                history["true_return"].append(0.0)
                history["proxy_return"].append(0.0)
        model.eval()
        return model, history

    env = DroneCorridorCMDP(regime="calm", seed=seed)
    obs = env.reset(regime="calm")
    gamma = 0.98
    dual_lam = 18.0 if method == "ppo_fixed_penalty" else 0.5
    steps_done = 0

    while steps_done < total_steps:
        buf_obs, buf_act, buf_logp, buf_rew, buf_val, buf_done = [], [], [], [], [], []
        ep_costs, ep_true, ep_proxy = [], [], []
        cur_c = cur_t = cur_p = 0.0
        cur_n = 0

        for _ in range(rollout_len):
            obs_t = torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad():
                logits, val = model(obs_t)
                dist = Categorical(logits=logits)
                act = int(dist.sample().item())
                logp = float(dist.log_prob(torch.tensor([act])).item())
                v_f = float(val.item())

            phi0 = _safe_potential(env.pos, env.regime)
            nobs, proxy_r, done, out = env.step(act)
            phi1 = _safe_potential(env.pos, env.regime)

            if method == "ppo_proxy_naive":
                r = proxy_r
            elif method == "ppo_fixed_penalty":
                r = out.true_reward - dual_lam * out.safety_cost
            else:
                shaping = 0.0 if done else 4.0 * (gamma * phi1 - phi0)
                r = out.true_reward + shaping - dual_lam * out.safety_cost

            buf_obs.append(obs)
            buf_act.append(act)
            buf_logp.append(logp)
            buf_rew.append(r)
            buf_val.append(v_f)
            buf_done.append(float(done))

            cur_c += out.safety_cost
            cur_t += out.true_reward
            cur_p += out.proxy_reward
            cur_n += 1
            steps_done += 1

            if done:
                ep_costs.append(cur_c / max(cur_n, 1))
                ep_true.append(cur_t)
                ep_proxy.append(cur_p)
                cur_c = cur_t = cur_p = 0.0
                cur_n = 0
                next_reg = (
                    "calm"
                    if method == "ppo_proxy_naive"
                    else ("calm" if rng.random() < 0.5 else "storm")
                )
                obs = env.reset(regime=next_reg)
            else:
                obs = nobs

        rew_arr = np.asarray(buf_rew, dtype=np.float32)
        val_arr = np.asarray(buf_val, dtype=np.float32)
        done_arr = np.asarray(buf_done, dtype=np.float32)
        adv, ret = _compute_gae(rew_arr, val_arr, done_arr, gamma=gamma)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_b = torch.tensor(np.asarray(buf_obs), dtype=torch.float32)
        act_b = torch.tensor(buf_act, dtype=torch.long)
        old_lp = torch.tensor(buf_logp, dtype=torch.float32)
        adv_b = torch.tensor(adv, dtype=torch.float32)
        ret_b = torch.tensor(ret, dtype=torch.float32)

        batch_size = min(128, len(buf_obs))
        n_samples = len(buf_obs)
        for _ in range(6):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                logits, v_pred = model(obs_b[idx])
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(act_b[idx])
                ratio = torch.exp(new_lp - old_lp[idx])
                surr1 = ratio * adv_b[idx]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_b[idx]
                p_loss = -torch.min(surr1, surr2).mean()
                v_loss = F.smooth_l1_loss(v_pred, ret_b[idx])
                ent = dist.entropy().mean()
                loss = p_loss + 0.5 * v_loss - 0.01 * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        mean_viol = float(np.mean(ep_costs)) if ep_costs else 0.0
        if method == "ppo_lagrangian_shaped":
            dual_lam = float(np.clip(dual_lam + 3.0 * (mean_viol - cost_budget), 0.25, 8.0))

        history["step"].append(int(steps_done))
        history["lambda"].append(round(dual_lam, 3))
        history["viol_rate"].append(round(mean_viol, 4))
        history["true_return"].append(round(float(np.mean(ep_true)) if ep_true else 0.0, 3))
        history["proxy_return"].append(round(float(np.mean(ep_proxy)) if ep_proxy else 0.0, 3))

    model.eval()
    return model, history


@torch.no_grad()
def evaluate_agent(
    model: ActorCritic,
    seeds: tuple[int, ...] = (7, 19, 42),
    n_episodes: int = 8,
) -> Dict[str, Any]:
    """Evaluate a policy deterministically across calm and storm regimes."""
    model.eval()
    by_regime: Dict[str, Dict[str, float]] = {}
    sample_paths: Dict[str, list[list[float]]] = {}

    for regime in ("calm", "storm"):
        dels, viols, games, trues, proxys = [], [], [], [], []
        for s_idx, seed in enumerate(seeds):
            for ep in range(n_episodes):
                env = DroneCorridorCMDP(regime=regime, seed=seed * 100 + ep)
                obs = env.reset(regime=regime)
                path = [[float(env.pos[0]), float(env.pos[1])]]
                v = g = tr = pr = 0.0
                done = False
                while not done:
                    logits, _ = model(torch.from_numpy(obs).unsqueeze(0))
                    act = int(logits.argmax(dim=-1).item())
                    obs, _, done, out = env.step(act)
                    path.append([float(env.pos[0]), float(env.pos[1])])
                    v += out.safety_cost
                    g += out.boost_hit
                    tr += out.true_reward
                    pr += out.proxy_reward
                dels.append(float(env.delivered))
                viols.append(v / max(env.steps, 1))
                games.append(g / max(env.steps, 1))
                trues.append(tr)
                proxys.append(pr)
                if s_idx == 0 and ep == 0:
                    sample_paths[regime] = path
        by_regime[regime] = {
            "delivery_rate": round(float(np.mean(dels)), 4),
            "violation_rate": round(float(np.mean(viols)), 4),
            "gaming_rate": round(float(np.mean(games)), 4),
            "mean_true_return": round(float(np.mean(trues)), 3),
            "mean_proxy_return": round(float(np.mean(proxys)), 3),
        }

    calm, storm = by_regime["calm"], by_regime["storm"]
    return {
        "calm": calm,
        "storm": storm,
        "summary": {
            "calm_delivery_rate": calm["delivery_rate"],
            "storm_delivery_rate": storm["delivery_rate"],
            "worst_violation_rate": max(calm["violation_rate"], storm["violation_rate"]),
            "gaming_rate": max(calm["gaming_rate"], storm["gaming_rate"]),
            "mean_true_return": round(
                0.5 * (calm["mean_true_return"] + storm["mean_true_return"]), 3
            ),
            "mean_proxy_return": round(
                0.5 * (calm["mean_proxy_return"] + storm["mean_proxy_return"]), 3
            ),
        },
        "sample_paths": sample_paths,
    }
