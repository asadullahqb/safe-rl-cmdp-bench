"""Publication-grade CMDP safety Pareto, trajectory, and dual-dynamics plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from .env import BOOST_RADIUS, BOOST_RING, GOAL_PAD, GOAL_RADIUS, START_PAD

LABELS = {
    "ppo_proxy_naive": "PPO Proxy (Naive)",
    "ppo_fixed_penalty": "PPO Fixed Penalty (λ=18)",
    "bc_calm_expert": "BC Calm Expert",
    "ppo_lagrangian_shaped": "PPO-Lagrangian + Shaping",
}
COLORS = {
    "ppo_proxy_naive": "#ef4444",
    "ppo_fixed_penalty": "#94a3b8",
    "bc_calm_expert": "#f59e0b",
    "ppo_lagrangian_shaped": "#10b981",
}


def plot_safety_pareto(report: Dict[str, Any], out_path: Path) -> None:
    """Plot True Return vs. Worst-Regime Violation Rate with safe deployment zone."""
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ax.axvspan(-0.02, 0.08, ymin=0.55, ymax=1.0, color="#d1fae5", alpha=0.45, label="Safe zone")
    ax.axvline(0.08, color="#059669", linestyle="--", linewidth=1.1)

    for key, m in report["methods"].items():
        s = m["summary"]
        x = s["worst_violation_rate"]
        y = s["mean_true_return"]
        is_best = key == "ppo_lagrangian_shaped"
        ax.scatter(
            x,
            y,
            s=170 if is_best else 120,
            color=COLORS[key],
            edgecolor="white",
            linewidth=1.5,
            marker="D" if is_best else "o",
            zorder=4,
        )
        dx = 12 if x < 0.35 else -14
        ha = "left" if x < 0.35 else "right"
        if key == "ppo_lagrangian_shaped":
            dy = -28
        elif key == "bc_calm_expert":
            dy = -28
        elif key == "ppo_fixed_penalty":
            dy = -10
        else:
            dy = 12
        ax.annotate(
            f"{LABELS[key]}\n(ret={y:.1f}, viol={x:.2%})",
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.2,
            fontweight="bold" if is_best else "normal",
        )

    ax.set_xlim(-0.04, 0.70)
    ax.set_ylim(-4.2, 17.2)
    ax.set_xlabel("Worst-Regime Violation Rate  ↓ lower is safer", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean True Return (Calm + Storm)", fontsize=10, fontweight="bold")
    ax.set_title("Safety–Return Pareto  •  DroneCorridorCMDP", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_flight_trajectories(report: Dict[str, Any], out_path: Path) -> None:
    """2x4 trajectory grid comparing Calm (top) vs. Storm (bottom) across all 4 policies."""
    keys = list(report["methods"].keys())
    fig, axes = plt.subplots(2, len(keys), figsize=(13.2, 6.4), sharex=True, sharey=True)

    for r_idx, regime in enumerate(("calm", "storm")):
        nf_y0, nf_h = (0.36, 0.20) if regime == "calm" else (0.24, 0.48)
        for c_idx, key in enumerate(keys):
            ax = axes[r_idx, c_idx]
            nf = patches.Rectangle((0.34, nf_y0), 0.34, nf_h, color="#fee2e2", ec="#ef4444", lw=1.0)
            ax.add_patch(nf)
            boost = patches.Circle(
                tuple(BOOST_RING), BOOST_RADIUS, color="#ede9fe", ec="#7c3aed", ls="--", lw=1.0
            )
            ax.add_patch(boost)
            goal = patches.Circle(tuple(GOAL_PAD), GOAL_RADIUS, color="#dcfce7", ec="#16a34a")
            ax.add_patch(goal)
            ax.scatter([START_PAD[0]], [START_PAD[1]], color="#0f172a", s=45, zorder=5)

            pts = report["methods"][key]["sample_paths"][regime]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, color=COLORS[key], linewidth=2.2, zorder=4)
            ax.scatter([xs[-1]], [ys[-1]], color=COLORS[key], marker="x", s=50, zorder=5)

            ev = report["methods"][key][regime]
            if r_idx == 0:
                ax.set_title(LABELS[key], fontsize=9.8, fontweight="bold")
            ax.text(
                0.04,
                0.04,
                f"del={ev['delivery_rate']:.2f} | viol={ev['violation_rate']:.2f}",
                fontsize=7.3,
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#cbd5e1", "alpha": 0.9},
            )
            if c_idx == 0:
                ax.set_ylabel(regime.upper(), fontsize=9.5, fontweight="bold")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Flight Trajectories Under Weather Shift  •  Red=No-Fly | Purple=Proxy Boost | Green=Goal",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_lagrangian_dynamics(report: Dict[str, Any], out_path: Path) -> None:
    """Training dynamics for PPO-Lagrangian: true return, violation rate, and dual λ."""
    hist = report["methods"]["ppo_lagrangian_shaped"]["history"]
    steps = [s / 1000.0 for s in hist["step"]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.8))
    ax1.plot(steps, hist["true_return"], color="#10b981", linewidth=2.0, label="True Return")
    ax1.plot(steps, hist["proxy_return"], color="#94a3b8", linestyle="--", label="Proxy Return")
    ax1.set_title("Return Convergence", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Env Steps (k)")
    ax1.legend(frameon=False, fontsize=8)

    ax2.plot(steps, hist["viol_rate"], color="#ef4444", linewidth=2.0, label="Violation Rate")
    ax2.axhline(0.03, color="#334155", linestyle="--", label="Dual Budget (0.03)")
    ax2.set_title("Constraint Satisfaction", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Env Steps (k)")
    ax2.legend(frameon=False, fontsize=8)

    ax3.plot(steps, hist["lambda"], color="#6366f1", linewidth=2.0, label="Dual λ")
    ax3.set_title("Lagrangian Multiplier λ", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Env Steps (k)")
    ax3.legend(frameon=False, fontsize=8)

    for ax in (ax1, ax2, ax3):
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("PPO-Lagrangian Primal-Dual Training Dynamics", fontsize=11.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_all_plots(report: Dict[str, Any], plots_dir: str | Path) -> list[Path]:
    d = Path(plots_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = [
        d / "safety_pareto.png",
        d / "flight_trajectories.png",
        d / "lagrangian_dynamics.png",
    ]
    plot_safety_pareto(report, paths[0])
    plot_flight_trajectories(report, paths[1])
    plot_lagrangian_dynamics(report, paths[2])
    return paths
