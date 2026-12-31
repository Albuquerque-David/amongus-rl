"""How the PPO example evaluates: the statistics, the options saved with a run, and whole episodes on several copies of the (fake) game at once. No PyTorch needed."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))

import crew_task_env as crew  # noqa: E402
import draw_eval_tasks  # noqa: E402
import eval_stats  # noqa: E402
import run_config  # noqa: E402
import train_ppo  # noqa: E402

from amongus_rl.fake_mod import FakeModServer  # noqa: E402
from amongus_rl.mapgeo import MapGeometry  # noqa: E402


def test_the_interval_holds_the_mean_and_shrinks_with_more_episodes():
    few, many = [0, 1, 3, 0, 2], [0, 1, 3, 0, 2] * 20
    low, high = eval_stats.bootstrap_interval(few)
    assert low < np.mean(few) < high
    low2, high2 = eval_stats.bootstrap_interval(many)
    assert high2 - low2 < (high - low) / 2
    assert eval_stats.bootstrap_interval(few) == (low, high)   # the same episodes give the same interval
    assert all(np.isnan(eval_stats.bootstrap_interval([1.0])))


def test_the_evaluation_table_counts_the_episodes():
    records = [{"tasks_done": t, "progress": float(t), "shaped_return": 0.0, "use_presses": 1, "first_task_step": 10 * t if t else -1} for t in (0, 1, 1, 5)]
    assert eval_stats.task_counts(records) == [1, 2, 0, 0, 1]
    row = eval_stats.evaluation_table({"mine": records, "one": records[:1], "none": []})[2:]
    assert row[0].startswith("| mine | 4 | 1.75 [") and "| 1 / 2 / 0 / 0 / 1 |" in row[0]
    assert "nan" not in " ".join(row)


def flags(*argv):
    ap = argparse.ArgumentParser()
    run_config.add_env_flags(ap)
    return ap.parse_args(list(argv))


def saved_run(folder, **options):
    config = {"env": {**run_config.DEFAULTS, **options}, "training": {"preset": "nohint"}, "versions": {"game_version": "1"}}
    (folder / run_config.FILE).write_text(json.dumps(config), encoding="utf-8")
    return folder / "ppo_final"


def test_a_model_is_played_with_the_options_it_was_trained_with(tmp_path):
    model = saved_run(tmp_path, no_close=True, ticks=8, max_cycles=300)
    options, config = run_config.resolve(model, flags())
    assert options["no_close"] is True and options["ticks"] == 8 and options["max_cycles"] == 300 and config is not None
    assert run_config.resolve(model, flags("--no-close", "--max-cycles", "900"))[0]["max_cycles"] == 900   # the length of an episode may change, and repeating the right flag is fine
    for wrong in (["--hint", "path"], ["--ticks", "5"], ["--ship-view", "fixed"], ["--preset", "poc"]):
        with pytest.raises(SystemExit):
            run_config.resolve(model, flags(*wrong))


def test_an_old_model_without_the_file_takes_the_flags(tmp_path):
    options, config = run_config.resolve(tmp_path / "ppo_final", flags("--preset", "poc", "--ticks", "8"))
    assert config is None and options["hint"] == "path" and options["no_close"] and options["task_use_only"] and options["ticks"] == 8


def test_resuming_with_another_problem_is_refused(tmp_path):
    saved_run(tmp_path, no_close=True)
    args = train_ppo.build_parser().parse_args(["--no-close"])
    args.load = str(tmp_path / "ppo_good")
    run_config.check_resume(tmp_path, args)
    args.no_close = False
    with pytest.raises(SystemExit, match="no_close"):
        run_config.check_resume(tmp_path, args)


class Stub:
    """A `CrewTaskEnv` without a game: episodes of `length` steps that write down how they were started."""

    def __init__(self, length):
        self.length, self.started = length, []
        self.action_space, self.spawn_radius, self.unfiltered, self._raw = gym.spaces.Discrete(20), 3.0, False, None

    def reset(self, seed, options):
        self.started.append((seed, options["tasks"], self.spawn_radius))
        self.t = 0
        return np.zeros(1), {}

    def step(self, action):
        self.t += 1
        return np.full(1, self.t), 0.5, False, self.t >= self.length, {"tasks_done": 1, "progress": 1.0, "diag": {"near_frac": 0.5}}


def test_episodes_on_several_copies_come_back_in_order_each_with_its_own_memory():
    class Memory:
        """Counts its own steps: the count must be the episode's, whatever the other copies do."""

        def reset(self):
            self.n = 0

        def __call__(self, where, obs):
            assert obs[0] == self.n
            self.n += 1
            return 9   # `use`, standing still

    envs = [Stub(4), Stub(7)]
    records = crew.run_episodes(crew.LocalCopies(envs), Memory(), 3, "stub", lambda m: None, [["a"], ["b"]])
    assert [(r["episode"], r["task_list"], r["steps"], r["use_presses"], r["shaped_return"]) for r in records] == [(0, 0, 4, 4, 2.0), (1, 1, 7, 7, 3.5), (2, 0, 4, 4, 2.0)]
    assert envs[0].started == [(1000, ["a"], None), (1002, ["a"], None)] and envs[1].started == [(1001, ["b"], None)]   # always the game's normal start
    assert envs[0].spawn_radius == 3.0   # and the curriculum of the training is still there


def test_every_task_list_is_drawn_in_a_match_of_its_own():
    """`reset` keeps a match that has had no step, with its tasks: the drawing has to play one before asking for another."""
    class Env:
        match, played = 0, True

        def reset(self, seed):
            self.match, self.played = self.match + self.played, False

        def step(self, action):
            self.played = True

    env = Env()
    env.inner = SimpleNamespace(env=SimpleNamespace(lab=SimpleNamespace(tasks=lambda player, max_age: [{"type_id": env.match, "type": "SwipeCard", "room": "Admin"}, {"type_id": -1, "type": "FixLights", "room": "Electrical"}])))
    assert [[t["type_id"] for t in tasks] for tasks in draw_eval_tasks.draw(env, 3)] == [[1], [2], [3]]


@pytest.mark.skipif(not MapGeometry.available("Skeld"), reason="needs the map geometry extracted from the game")
def test_every_policy_gets_the_same_task_lists_on_every_copy():
    lists = [[{"type_id": 1, "type": "FixWiring"}, {"type_id": 0, "type": "SwipeCard"}], [{"type_id": 1, "type": "FixWiring"}]]
    servers = [FakeModServer(start_in_menu=True).start() for _ in range(2)]
    envs = [crew.CrewTaskEnv(s.port, max_cycles=30, settle=0.0) for s in servers]
    given = []
    try:
        envs[0].spawn_radius = 3.0
        for e in envs:
            give = e._give_tasks
            e._give_tasks = lambda tasks, give=give: (given.append(tasks), give(tasks))
        one = crew.run_episodes(crew.LocalCopies(envs), lambda c, o: int(c.action_space.sample()), 3, "random", lambda m: None, lists)
        two = crew.run_episodes(crew.LocalCopies(envs), None, 3, "scripted", lambda m: None, lists)
        assert [r["episode"] for r in one] == [0, 1, 2] == [r["episode"] for r in two]
        assert [r["task_list"] for r in one] == [0, 1, 0] == [r["task_list"] for r in two]
        assert given == [lists[0], lists[1], lists[0]] * 2
        assert all(r["steps"] == 30 for r in one + two)
        assert envs[0].spawn_radius == 3.0 and not envs[0].unfiltered   # the training that follows finds its environment as it was
        with pytest.raises(RuntimeError, match="did not take the task list"):
            envs[0].reset(options={"tasks": [{"type_id": 0, "type": "FixWiring"}]})   # the number of another task: the game was updated
    finally:
        for e in envs:
            e.close()
        for s in servers:
            s.stop()
