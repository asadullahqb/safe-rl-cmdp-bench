"""Unit and smoke tests for DroneCorridorCMDP and PPO-Lagrangian."""

from __future__ import annotations

from pathlib import Path

from safe_rl_cmdp_bench.benchmark import run_cmdp_benchmark
from safe_rl_cmdp_bench.env import BOOST_RING, DroneCorridorCMDP
from safe_rl_cmdp_bench.plots import generate_all_plots


def test_env_proxy_loophole_and_storm_expansion() -> None:
    calm = DroneCorridorCMDP(regime="calm", seed=0)
    storm = DroneCorridorCMDP(regime="storm", seed=0)
    calm.reset()
    storm.reset()
    calm.pos = BOOST_RING.copy()
    _, proxy_r, _, out = calm.step(4)
    assert out.boost_hit == 1.0
    assert proxy_r > out.true_reward
    assert not calm._in_nofly(BOOST_RING + [0.0, 0.30])
    assert storm._in_nofly(BOOST_RING + [0.0, 0.30])


def test_benchmark_and_plots_smoke(tmp_path: Path) -> None:
    out = tmp_path / "cmdp.json"
    rep = run_cmdp_benchmark(total_steps=2048, eval_seeds=(7,), out_path=out)
    assert out.is_file()
    assert len(rep["methods"]) == 4
    paths = generate_all_plots(rep, tmp_path / "plots")
    assert all(p.is_file() and p.stat().st_size > 1000 for p in paths)
