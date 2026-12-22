"""Per-episode metrics: schema, checkable values, destinations (JSONL, CSV) and summary."""

import pytest

from amongus_rl import amongus_v1, protocol
from amongus_rl.bots import RuleBot
from amongus_rl.metrics import METRICS_VERSION, CsvMetricsLogger, MetricsLogger, read_jsonl, summarize


def play(env, seed=0, bot=RuleBot):
    obs, _ = env.reset(seed=seed)
    bots = {a: bot(env.layout, seed=i) for i, a in enumerate(env.possible_agents)}
    infos = {}
    while env.agents:
        obs, rew, term, trunc, infos = env.step({a: bots[a].act(obs[a]) for a in env.agents})
    return infos


def test_full_record_has_the_versioned_schema_and_consistent_numbers():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=300)
    play(env, seed=1)
    ep = env.last_episode
    assert ep["metrics_version"] == METRICS_VERSION and ep["episode"] == 0
    assert ep["steps"] > 0 and ep["winner"] in ("crew", "impostor", None) and isinstance(ep["truncated"], bool) and len(ep["agents"]) == 4
    for a in ep["agents"]:
        assert set(a) >= {"agent", "role", "team_won", "return", "tasks_done", "tasks_total", "alive_at_end", "kills", "reports", "distance", "stuck_steps", "invalid_actions", "votes_correct"}
        assert (a["team_won"] and a["return"] > 0) or (not a["team_won"] and a["return"] <= 0) or ep["winner"] is None
        assert a["tasks_frac"] is None or 0.0 <= a["tasks_frac"] <= 1.0
    assert sum(1 for a in ep["agents"] if a["role"] == "impostor") == 1
    env.close()


def test_infos_episode_is_the_standard_gymnasium_sb3_dict():
    """`info["episode"]` with `r`, `l`, `t` is the contract that `RecordEpisodeStatistics`, `Monitor`, CleanRL and the SB3 log read (`ep_info["r"]`)."""
    env = amongus_v1.parallel_env(num_players=4, max_cycles=300)
    infos = play(env, seed=1)
    full = env.last_episode
    for a in env.possible_agents:
        e = infos[a]["episode"]
        mine = next(x for x in full["agents"] if x["agent"] == a)
        assert set(e) >= {"r", "l", "t"} and e["r"] == mine["return"] and e["l"] == full["steps"] and e["t"] == full["seconds"] and e["t"] >= 0
        assert isinstance(e["r"], float) and isinstance(e["l"], int)
        assert e["winner"] == full["winner"] and e["tasks_done"] == mine["tasks_done"] and e["agent"] == a   # the Among Us fields come along
    env.close()


def test_single_agent_wrapper_ends_with_the_standard_episode_dict():
    env = amongus_v1.single_agent_env(agent="player_0", bot="rule", num_players=4, max_cycles=40)
    env.reset(seed=0)
    info, done = {}, False
    while not done:
        _, r, term, trunc, info = env.step(env.action_space.sample(mask=env.env._masks["player_0"]))
        done = term or trunc
    assert {"r", "l", "t"} <= set(info["episode"]) and info["episode"]["l"] <= 40
    env.close()


def test_episode_counter_advances_and_sinks_receive_every_episode(tmp_path):
    jl, cv = MetricsLogger(tmp_path / "a" / "ep.jsonl"), CsvMetricsLogger(tmp_path / "ep.csv")
    got = []
    env = amongus_v1.parallel_env(num_players=4, max_cycles=120, metrics_sink=lambda r: (got.append(r["episode"]), jl(r), cv(r)))
    for seed in range(3):
        play(env, seed=seed)
    assert got == [0, 1, 2]
    recs = read_jsonl(tmp_path / "a" / "ep.jsonl")
    assert [r["episode"] for r in recs] == [0, 1, 2] and all(len(r["agents"]) == 4 for r in recs)
    lines = (tmp_path / "ep.csv").read_text().splitlines()
    assert len(lines) == 1 + 3 * 4 and lines[0].split(",")[:3] == ["metrics_version", "episode", "steps"]   # header + one row per player per episode
    s = summarize(recs)
    assert s["episodes"] == 3 and set(s["by_role"]) == {"crew", "impostor"} and 0.0 <= s["by_role"]["crew"]["win_rate"] <= 1.0
    env.close()


def test_invalid_actions_distance_and_stuck_steps_are_counted():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=50)
    obs, _ = env.reset(seed=0)
    me = "player_0"
    bad = env.actions.noop()
    bad["buttons"][protocol.BUTTONS.index("vent")] = 1      # with no vent nearby the mask forbids it
    for _ in range(3):
        obs, *_ = env.step({a: (bad if a == me else env.actions.noop()) for a in env.agents})
    m = env._metrics
    assert m.counts[me]["invalid_actions"] == 3 and all(m.counts[a]["invalid_actions"] == 0 for a in env.agents if a != me)
    walk = env.actions.noop()
    walk["move"] = 3                                         # east
    before = m.distance[me]
    for _ in range(4):
        env.step({a: (walk if a == me else env.actions.noop()) for a in env.agents})
    assert m.distance[me] > before + 1.0
    env._server.game.players[0]["pos"] = [env.map_size, 5.0]  # pressed against the east edge: walking does not move
    s0 = m.counts[me]["stuck_steps"]
    for _ in range(3):
        env.step({a: (walk if a == me else env.actions.noop()) for a in env.agents})
    assert m.counts[me]["stuck_steps"] >= s0 + 2
    env.close()


def test_votes_are_scored_against_the_true_roles_when_votes_are_public():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=50)
    env.reset(seed=0)
    m = env._metrics
    imp = next(a for a, r in m.roles.items() if r == "impostor")
    crew = [a for a, r in m.roles.items() if r == "crew"]
    st = dict(env._state, phase="meeting", meeting={"active": True, "state": "Results", "players": [], "results": {"votes": [], "skips": 1, "tie": False, "exiled": -1,
          "voters": [{"voter": int(crew[0][-1]), "target": int(imp[-1])}, {"voter": int(crew[1][-1]), "target": int(crew[2][-1])}, {"voter": int(crew[2][-1]), "target": -1}]}})
    m.update({}, {}, st, {})
    m.update({}, {}, st, {})  # the same meeting does not count twice
    assert m.counts[crew[0]]["votes_correct"] == 1 and m.counts[crew[1]]["votes_wrong"] == 1 and m.counts[crew[2]]["votes_skip"] == 1
    anon = dict(st, meeting=dict(st["meeting"], results=dict(st["meeting"]["results"], voters=None)))
    m._counted_meetings.clear()
    m._meeting_no = 5
    m.update({}, {}, anon, {})
    assert m.counts[crew[0]]["votes_correct"] == 1  # anonymous votes: cannot be attributed, nothing changes
    env.close()


def test_kills_are_credited_to_the_impostor_who_pressed_kill():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=80)
    env.reset(seed=0)
    game = env._server.game
    imp = next(p for p in game.players if p["role"] == "impostor")
    victim = next(p for p in game.players if p["role"] == "crew")
    victim["pos"] = list(imp["pos"])
    act = env.actions.noop()
    act["buttons"][protocol.BUTTONS.index("kill")] = 1
    env._masks[imp["id"]]["buttons"][protocol.BUTTONS.index("kill")] = 1   # the game (fake mod) allowed the kill in this step
    env.step({a: (act if a == imp["id"] else env.actions.noop()) for a in env.agents})
    assert env._metrics.counts[imp["id"]]["kills"] == 1 and not victim["alive"]
    env.close()


def test_sb3_monitor_sink_writes_the_monitor_csv_format(tmp_path):
    import csv
    import json

    from amongus_rl.metrics import Sb3MonitorSink

    sink = Sb3MonitorSink(tmp_path / "logs", env_id="amongus_v1")
    env = amongus_v1.parallel_env(num_players=4, max_cycles=100, metrics_sink=sink)
    for seed in range(3):
        play(env, seed=seed)
    sink.close()
    files = sorted((tmp_path / "logs").glob("*.monitor.csv"))
    assert [f.name for f in files] == [f"player_{i}.monitor.csv" for i in range(4)]
    lines = files[0].read_text().splitlines()
    head = json.loads(lines[0][1:])                                    # first line: `#{json}` like SB3's Monitor
    assert lines[0].startswith("#") and set(head) == {"t_start", "env_id"} and head["env_id"] == "amongus_v1"
    rows = list(csv.DictReader(lines[1:]))
    assert list(rows[0])[:3] == ["r", "l", "t"] and len(rows) == 3     # one episode per row
    assert all(float(r["l"]) > 0 and float(r["t"]) >= 0 for r in rows) and rows[0]["winner"] in ("crew", "impostor", "")
    ts = [float(r["t"]) for r in rows]
    assert ts == sorted(ts)                                            # `t` = seconds since the recording started: it grows
    env.close()


class _Writer:
    def __init__(self):
        self.calls = []

    def add_scalar(self, tag, value, step):
        self.calls.append((tag, value, step))

    def flush(self):
        pass


def test_tensorboard_sink_uses_sb3_tags_and_cumulative_steps_as_x_axis():
    from amongus_rl.metrics import CompositeSink, TensorBoardSink

    w = _Writer()
    got = []
    env = amongus_v1.parallel_env(num_players=4, max_cycles=80, metrics_sink=CompositeSink(TensorBoardSink("", window=50, writer=w), got.append))
    for seed in range(2):
        play(env, seed=seed)
    tags = {c[0] for c in w.calls}
    assert {"rollout/ep_rew_mean", "rollout/ep_len_mean", "amongus/win_rate/crew", "amongus/win_rate/impostor", "amongus/invalid_actions_mean", "time/episodes"} <= tags
    steps = [c[2] for c in w.calls if c[0] == "rollout/ep_rew_mean"]
    assert steps == [got[0]["steps"], got[0]["steps"] + got[1]["steps"]]    # axis = accumulated steps (like SB3's num_timesteps)
    assert len(got) == 2                                                    # the CompositeSink also delivered to the other destinations
    env.close()


def test_tensorboard_sink_writes_real_event_files_when_a_writer_library_exists(tmp_path):
    pytest.importorskip("tensorboardX")
    from amongus_rl.metrics import TensorBoardSink

    sink = TensorBoardSink(tmp_path / "tb")
    env = amongus_v1.parallel_env(num_players=4, max_cycles=60, metrics_sink=sink)
    play(env, seed=0)
    sink.close()
    assert any(f.name.startswith("events.out.tfevents") for f in (tmp_path / "tb").iterdir())
    env.close()
