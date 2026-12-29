"""The training flow (RL and MARL) with a learner that learns nothing, and the live plot. Uses the fake mod: no game needed."""

import numpy as np
import pytest

from amongus_rl import amongus_v1
from amongus_rl.plots import MARL_CHARTS, RL_CHARTS, LivePlot
from amongus_rl.training import NullLearner, StatsTracker, run_parallel, run_single_agent


def test_null_learner_reports_constant_values_and_never_changes():
    learner = NullLearner(learning_rate=1e-3)
    first = learner.update()
    assert first["train/learning_rate"] == 1e-3 and first["train/loss"] == 0.0
    assert learner.update()["train/learning_rate"] == 1e-3 and learner.update()["train/updates"] == 3.0
    linear = NullLearner(learning_rate=1.0, schedule="linear", total_updates=4)
    lrs = [linear.update()["train/learning_rate"] for _ in range(5)]
    assert lrs == [0.75, 0.5, 0.25, 0.0, 0.0]
    with pytest.raises(ValueError):
        NullLearner(policy="bogus")


def test_marl_flow_runs_episodes_and_collects_metrics():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=25)
    seen: list[dict] = []
    out = run_parallel(env, NullLearner(), steps=120, update_every=10, log_every=10, print_every=0, on_log=lambda n, v: seen.append(v))
    assert out["time/total_steps"] == 120 and out["game/episodes"] >= 4          # 25-step episodes (truncated) -> several episodes in 120 steps
    assert "rollout/ep_rew_mean" in out and "train/learning_rate" in out and out["rollout/ep_len_mean"] > 0
    assert any("train/loss" in v for v in seen) and any("time/steps_per_second" in v for v in seen)
    env.close()


def test_rl_flow_with_bots_and_noop_policy():
    env = amongus_v1.single_agent_env(agent="player_0", bot="rule", num_players=4, max_cycles=20)
    out = run_single_agent(env, NullLearner(policy="noop"), steps=80, update_every=8, log_every=8, print_every=0)
    assert out["time/total_steps"] == 80 and out["game/episodes"] >= 3
    assert 0.0 <= out["game/tasks_done_frac"] <= 1.0
    env.close()


def test_tracker_averages_the_window_and_counts_crew_wins():
    t = StatsTracker(window=2)
    rec = lambda ret, winner: {"steps": 10, "winner": winner, "agents": [{"agent": "player_0", "role": "crew", "return": ret, "tasks_done": 1, "tasks_total": 2}]}  # noqa: E731
    for r, w in ((1.0, "crew"), (-1.0, "impostor"), (-1.0, "impostor")):
        t.add_episode(rec(r, w))
    v = t.values()
    assert v["rollout/ep_rew_mean"] == -1.0 and v["game/crew_win_rate"] == 0.0 and v["game/episodes"] == 3.0 and v["game/tasks_done_frac"] == 0.5


def test_plot_keeps_the_data_and_draws_nothing_without_a_window():
    plot = LivePlot("test", MARL_CHARTS, show=False, min_interval=0.0)
    plot.draw(force=True)                                                # no window requested: nothing is drawn, nothing breaks
    for i in range(1, 40):
        plot.log(i * 10, {"rollout/ep_rew_mean": np.sin(i / 5), "train/learning_rate": 3e-4, "unknown/key": 1.0})
    plot.draw(force=True)
    assert plot._fig is None
    assert len(plot.series["rollout/ep_rew_mean"]) == 39 and plot.extra["unknown/key"] == 1.0
    assert plot.last_step == 390 and not plot.closed


def test_plot_figure_has_one_curve_per_logged_chart_and_a_centred_range_for_a_flat_one():
    plot = LivePlot("test", RL_CHARTS, show=False)
    for i in range(1, 30):
        plot.log(i, {"game/tasks_done_frac": i * 0.01, "train/learning_rate": 3e-4})
    fig = plot.figure()
    drawn = {ax.get_title(loc="left") for ax in fig.axes if ax.lines}
    assert drawn == {"Tasks done (all players)", "Learning rate"}        # only charts with data get curves
    lr_ax = next(ax for ax in fig.axes if ax.get_title(loc="left") == "Learning rate")
    lo, hi = lr_ax.get_ylim()
    assert lo < 3e-4 < hi                                                # a flat series sits in the middle of its range


def test_plot_saves_a_png(tmp_path):
    plot = LivePlot("test", RL_CHARTS, show=False)
    for i in range(1, 20):
        plot.log(i, {"rollout/ep_rew_mean": i * 0.1})
    plot.save_png(tmp_path / "sub" / "p.png", width=600, height=300, scale=1)
    assert (tmp_path / "sub" / "p.png").stat().st_size > 1000
    plot.close()


def test_plot_chart_specs_have_unique_tags():
    for charts in (RL_CHARTS, MARL_CHARTS):
        assert len({c.key for c in charts}) == len(charts)


def test_null_learner_random_nomouse_never_uses_the_mouse():
    from amongus_rl import amongus_v1

    env = amongus_v1.single_agent_env(agent="player_0", bot="rule", num_players=5, max_cycles=30)
    learner = NullLearner(policy="random_nomouse")
    learner.bind(env.env.actions)
    obs, _ = env.reset(seed=0)
    for _ in range(30):
        action = learner.act("player_0", obs, env.action_space)
        assert int(action["mouse"]["event"]) == 0
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            obs, _ = env.reset()
    with pytest.raises(ValueError):
        NullLearner(policy="nope")
