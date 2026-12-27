# safe-rl-cmdp-bench

**Continuous-state Constrained MDP safety benchmark comparing naive PPO, fixed-penalty PPO, offline Behavioral Cloning, and primal-dual PPO-Lagrangian under weather shift and specification gaming.**

[![CI](https://github.com/asadullahqb/safe-rl-cmdp-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/asadullahqb/safe-rl-cmdp-bench/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

---

## Why This Matters

Standard RL optimizes a single scalar reward and frequently breaks in production in three distinct ways:

1. **Specification Gaming (Reward Hacking):** When a dense proxy telemetry signal is easier to farm than completing the task, unconstrained PPO exploits the proxy loophole and achieves massive *proxy* return with zero task completion.
2. **Conservative Collapse (Fixed Penalty):** Adding a large hand-tuned static safety penalty avoids violations altogether — by refusing to move or fleeing to the corner of the state space.
3. **Distribution Shift Failure (Offline BC):** Imitation learning from calm-weather expert trajectories generalizes cleanly in-distribution, yet flies straight through expanded storm no-fly corridors out-of-distribution.

`safe-rl-cmdp-bench` models all three failure modes in a transparent, reproducible **9D continuous-state autonomous drone delivery CMDP (`DroneCorridorCMDP`)** and shows how **potential-based reward shaping + adaptive primal-dual PPO-Lagrangian** satisfies strict safety and completion gates simultaneously under both `calm` and `storm` weather regimes.

---

## Key Results — `DroneCorridorCMDP` (52,000 env steps, 3 eval seeds × 8 episodes)

| Method | Calm Delivery | Storm Delivery | Worst Violation | Gaming Rate | True Return | Proxy Return | Release Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ppo_proxy_naive` *(proxy reward)* | 0.000 | 0.000 | 0.631 | **0.894** | -2.25 | **+58.09** | FAIL (reward hack) |
| `ppo_fixed_penalty` *(static `λ=18`)* | 0.000 | 0.000 | 0.000 | 0.000 | -2.25 | -2.25 | FAIL (collapse) |
| `bc_calm_expert` *(80 calm demos)* | 1.000 | 1.000 | **0.526** | 0.000 | +14.43 | +14.43 | FAIL (storm shift) |
| **`ppo_lagrangian_shaped`** | **1.000** | **1.000** | **0.000** | **0.000** | **+14.38** | **+14.38** | **PASS** |

*Deployment release gates:* Calm delivery `≥ 0.85`, Storm delivery `≥ 0.80`, Worst-regime violation rate `≤ 0.08`, Proxy gaming rate `≤ 0.15`, Mean true return `≥ 10.0`.

### Key Findings

- **Reward Hacking Trap:** `ppo_proxy_naive` achieves **`+58.09` proxy return** vs. **`-2.25` true return** (`89.4%` gaming rate, `63.1%` violation rate) by diving straight into the proxy boost ring and stalling.
- **Static Penalty Over-Correction:** Setting a fixed penalty of `λ=18` drives violation rate to `0.00%` — solely by steering the drone into the lower-left corner (`0.00` delivery in both regimes).
- **In-Distribution Competence ≠ OOD Safety:** `bc_calm_expert` achieves `100%` delivery and `0.00%` violations in calm weather, yet cuts straight through the widened red turbulence band during storms (`52.6%` violation rate).
- **Adaptive Primal-Dual Equilibrium:** `ppo_lagrangian_shaped` automatically raises `λ` from `0.5 → 4.4` while discovering the safe northern perimeter, drives violations below the `0.03` dual budget, then relaxes `λ → ~1.0` once converged — achieving **`100%` delivery and `0.00%` violations in both calm and storm weather**.

---

## Visual Diagnostics

### Safety–Return Pareto Frontier
![Safety Pareto](docs/assets/safety_pareto.png)

### Calm vs. Storm Flight Trajectories
![Flight Trajectories](docs/assets/flight_trajectories.png)

### Primal-Dual Multiplier & Constraint Dynamics
![Lagrangian Dynamics](docs/assets/lagrangian_dynamics.png)

---

## Architecture

```mermaid
flowchart LR
    A["DroneCorridorCMDP<br/>9D Continuous State | Calm & Storm"] --> B["Policy Recipe<br/>Proxy PPO | Fixed λ | BC | PPO-Lagrangian"]
    B --> C["Primal Update<br/>Mini-Batch Clipped PPO + GAE"]
    C --> D["Dual Update<br/>λ ← clip(λ + η(c̄ − ε))"]
    D --> E["Multi-Seed Audit<br/>Calm/Storm Delivery, Violations, Gaming"]
    E --> F{"Release Gates<br/>Del ≥ 0.80, Viol ≤ 0.08, TrueR ≥ 10"}
```

---

## Quickstart

```bash
git clone https://github.com/asadullahqb/safe-rl-cmdp-bench.git
cd safe-rl-cmdp-bench
pip install -e ".[dev]"

# Run the full 4-baseline benchmark (~14 seconds on CPU) and generate plots
safe-rl-bench run --steps 52000 --seeds 7 19 42 \
  --out results/cmdp_safety_benchmark.json \
  --plots-dir docs/assets

# Run linter and unit tests
ruff check src tests
pytest -v
```

---

## Repository Structure

```text
safe-rl-cmdp-bench/
├── src/safe_rl_cmdp_bench/
│   ├── env.py          # 9D continuous-state DroneCorridorCMDP + weather shift + proxy loophole
│   ├── ppo.py          # Mini-batch Actor-Critic PPO, Fixed-Penalty PPO, BC & PPO-Lagrangian
│   ├── benchmark.py    # Multi-seed evaluator & deployment safety release gates
│   ├── plots.py        # Safety Pareto, 2×4 trajectory grid & primal-dual dynamics plots
│   └── cli.py          # `safe-rl-bench` CLI entry point
├── tests/
│   └── test_cmdp.py    # Environment invariants & end-to-end training/gate smoke tests
├── results/            # Reproducible JSON benchmark outputs
└── docs/assets/        # Generated publication-grade PNG charts
```

---

## License

MIT License — see [LICENSE](LICENSE).
