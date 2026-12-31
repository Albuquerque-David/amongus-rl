"""LLM chat (`amongus_rl.llm`): clients for Ollama and OpenAI-compatible servers, what the model is given (no hidden information), reply cleaning, failures, timing, rate limit,
the scripted-bot integration and the RL wrappers. The servers are fakes in this process: no network and no real model."""

import json
import logging
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from amongus_rl import amongus_v1, protocol
from amongus_rl.botapi import make_bot
from amongus_rl.llm import DEFAULT_SYSTEM_PROMPT, LLMChat, LLMChatParallelWrapper, LLMChatWrapper, LLMError, LLMSpeaker, chat_view, describe, sanitize
from amongus_rl.playerbot import PlayerBot

REPLY = "i was in admin, where was everyone?"


class FakeLLMServer:
    """A tiny model server: Ollama's `/api/chat` and the OpenAI-compatible `/v1/chat/completions`, with a configurable reply, delay and HTTP status."""

    def __init__(self, reply=REPLY, delay=0.0, status=200):
        self.reply, self.delay, self.status = reply, delay, status
        self.requests: list[tuple[str, dict, dict]] = []   # (path, body, headers)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server's name
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                outer.requests.append((self.path, body, dict(self.headers)))
                time.sleep(outer.delay)
                if outer.status != 200:
                    self.send_response(outer.status)
                    self.end_headers()
                    return
                if self.path == "/api/chat":
                    out = {"model": body.get("model"), "message": {"role": "assistant", "content": outer.reply}, "done": True}
                elif self.path == "/v1/chat/completions":
                    out = {"choices": [{"index": 0, "message": {"role": "assistant", "content": outer.reply}}]}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = FakeLLMServer()
    yield s
    s.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_env(n=5, **kw):
    env = amongus_v1.parallel_env(num_players=n, max_cycles=300, **kw)
    obs, infos = env.reset(seed=0)
    return env, obs, infos


def meeting_state(env, state="Discussion", reporter=-1):
    env._state["phase"] = "meeting"
    env._state["meeting"] = {"active": True, "state": state, "reporter": reporter, "anonymous": False,
                             "players": [{"id": i, "dead": not p["alive"], "voted": False} for i, p in enumerate(env._state["players"])], "results": None}
    for p in env._state["players"]:
        p["can"].update(targets=[q["id"] for q in env._state["players"] if q["alive"]], skip=True, chat=True)


MSG = [{"role": "user", "content": "hi"}]


# ---------------------------------------------------------------- clients
def test_ollama_backend_sends_the_native_request(server):
    llm = LLMChat(model="tiny", base_url=server.url, temperature=0.3, max_tokens=40)
    assert llm.url.endswith("/api/chat") and llm.complete(MSG) == REPLY
    path, body, _ = server.requests[-1]
    assert path == "/api/chat" and body["model"] == "tiny" and body["stream"] is False and body["messages"] == MSG
    assert body["options"]["temperature"] == 0.3 and body["options"]["num_predict"] == 40


@pytest.mark.parametrize("suffix", ["", "/v1"])
def test_openai_compatible_backend(server, suffix):
    llm = LLMChat(model="m", backend="openai", base_url=server.url + suffix, api_key="secret", max_tokens=33)
    assert llm.complete(MSG) == REPLY
    path, body, headers = server.requests[-1]
    assert path == "/v1/chat/completions" and body["max_tokens"] == 33 and body["model"] == "m"
    assert headers.get("Authorization") == "Bearer secret"


def test_bad_backend_is_refused():
    with pytest.raises(ValueError):
        LLMChat(backend="nope")


def test_unreachable_server_returns_nothing_and_warns_once(caplog):
    llm = LLMChat(base_url=f"http://127.0.0.1:{free_port()}", timeout=1.0)
    with pytest.raises(LLMError):
        llm.complete(MSG)
    with caplog.at_level(logging.WARNING, logger="amongus_rl.llm"):
        assert llm.ask(MSG) == "" and llm.ask(MSG) == ""
    assert len([r for r in caplog.records if r.name == "amongus_rl.llm"]) == 1


def test_timeout_and_http_errors_return_nothing():
    slow = FakeLLMServer(delay=1.5)
    broken = FakeLLMServer(status=500)
    try:
        t0 = time.perf_counter()
        assert LLMChat(base_url=slow.url, timeout=0.3).ask(MSG) == ""
        assert time.perf_counter() - t0 < 1.2
        assert LLMChat(base_url=broken.url).ask(MSG) == ""
    finally:
        slow.close()
        broken.close()


# ---------------------------------------------------------------- reply cleaning
def test_sanitize_fits_the_games_chat():
    assert sanitize("  hello\nthere  \n") == "hello there"
    assert sanitize('"i saw Ben vent"') == "i saw Ben vent"
    assert sanitize("Ada: it was Ben", name="Ada") == "it was Ben"
    assert sanitize("sus \U0001F600 #ben @all") == "sus ben all"
    assert sanitize("\u201cwhere\u201d \u2014 ok\u2026") == '"where" - ok...'
    assert sanitize("") == "" and sanitize("\U0001F600\U0001F600") == ""
    long = sanitize("word " * 60)
    assert len(long) <= protocol.MAX_CHAT and not long.endswith(" ") and long.endswith("word")
    blob = sanitize("x" * 300)
    assert len(blob) == protocol.MAX_CHAT
    space = amongus_v1.parallel_env(num_players=4).action_space("player_0")["chat"]
    for raw in ("hi!\nwho?", "naïve café ÷ ok", "ação, é isso", "a" * 500):
        assert space.contains(sanitize(raw)), raw


# ---------------------------------------------------------------- what the model is given
def test_prompt_never_contains_hidden_information(server):
    """Two worlds that differ only in what the crewmate cannot know (who the impostor is, where unseen players are) give exactly the same prompt."""
    env, _, infos = make_env(5)
    llm = LLMChat(base_url=server.url)
    pl = env._state["players"]

    def world(impostor, far):
        for i, p in enumerate(pl):
            p["alive"], p["role"], p["role_type"] = True, "impostor" if i == impostor else "crew", "Impostor" if i == impostor else "Crewmate"
        pl[0]["pos"], pl[1]["pos"] = [2.0, 2.0], [3.0, 2.0]          # player_1 in sight
        for k, xy in zip((2, 3, 4), far):
            pl[k]["pos"] = list(xy)                                   # out of sight
        sp = LLMSpeaker(llm, env.layout, 0)
        sp.observe(env._observe("player_0"), infos["player_0"])
        return sp.messages()[-1]["content"], sp

    text_a, sp = world(impostor=3, far=[(18.0, 18.0), (17.5, 12.3), (12.7, 19.1)])
    text_b, _ = world(impostor=2, far=[(15.2, 16.4), (19.0, 11.0), (16.6, 17.7)])
    assert text_a == text_b
    names = infos["player_0"]["names"]
    assert "You are a crewmate" in text_a and f"You can see right now: {names[1]}." in text_a
    assert "17.5" not in text_a and "12.3" not in text_a and "fellow impostor" not in text_a
    assert sp.view().teammates == [] and sp.view().visible == [names[1]]
    assert sp.messages()[0] == {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
    env.close()


def test_impostor_is_told_its_team_and_role():
    env, _, infos = make_env(6, num_impostors=2)
    pl = env._state["players"]
    for i, p in enumerate(pl):
        p["role"] = "impostor" if i in (1, 4) else "crew"
        p["role_type"] = "Shapeshifter" if i == 1 else "Impostor" if i == 4 else "Crewmate"
    view = chat_view(env._observe("player_1"), infos["player_1"], env.layout, 1)
    names = infos["player_1"]["names"]
    assert view.team == "impostor" and view.role == "Shapeshifter" and view.teammates == [names[4]] and view.tasks is None
    text = describe(view)
    assert "IMPOSTOR (role: Shapeshifter)" in text and f"fellow impostor(s): {names[4]}" in text
    env.close()


def test_the_prompt_has_the_chat_the_meeting_and_the_memory(server):
    env, _, infos = make_env(5)
    pl = env._state["players"]
    for p in pl:
        p["alive"], p["role"], p["role_type"] = True, "crew", "Crewmate"
    pl[0]["pos"], pl[1]["pos"], pl[2]["pos"], pl[3]["pos"], pl[4]["pos"] = [10, 10], [11, 10], [3, 3], [18, 18], [18, 2]
    sp = LLMSpeaker(LLMChat(base_url=server.url), env.layout, 0)
    sp.observe(env._observe("player_0"), infos["player_0"])                       # sees player_1
    pl[2]["alive"] = False
    meeting_state(env, reporter=1)
    sp.observe(env._observe("player_0"), {"chat": [{"from": "player_1", "text": "body in admin", "tick": 3, "dead": False}]})   # names come from the earlier infos
    text = sp.messages()[-1]["content"]
    names = infos["player_0"]["names"]
    assert f"called by {names[1]}" in text and f"Dead players: {names[2]}." in text
    assert f"{names[1]}: body in admin" in text and f"you saw {names[1]}" in text and "a meeting started" in text
    custom = LLMSpeaker(LLMChat(base_url=server.url, system_prompt=""), env.layout, 0, prompt_builder=lambda v: f"I am {v.name}")
    custom.observe(env._observe("player_0"), infos["player_0"])
    assert custom.messages() == [{"role": "user", "content": f"I am {names[0]}"}]
    env.close()


# ---------------------------------------------------------------- timing and rate limit on the fake mod
def _first_message(env, wrapper, agent="player_0", steps=200, pace=0.0):
    """Steps until `agent`'s message shows up in the chat; returns (step number, text, seconds of the step that sent it)."""
    for k in range(1, steps + 1):
        t0 = time.perf_counter()
        _, _, _, _, infos = wrapper.step({})
        took = time.perf_counter() - t0
        sent = [m["text"] for m in infos[agent].get("chat", []) if m["from"] == agent]
        if sent:
            return k, sent[0], took
        time.sleep(pace)
    return None, None, None


def test_wait_for_response_sends_in_the_same_step():
    slow = FakeLLMServer(delay=0.4)
    try:
        env = amongus_v1.parallel_env(num_players=4, max_cycles=300)
        w = LLMChatParallelWrapper(env, LLMChat(base_url=slow.url), agents=["player_0"], wait_for_response=True)
        w.reset(seed=0)
        k, text, took = _first_message(env, w)
        assert k == 1 and text == REPLY and took >= 0.35
        assert w.speakers["player_0"].sent == [REPLY] and w.speakers["player_0"].latencies[0] >= 0.35
        env.close()
    finally:
        slow.close()


def test_without_waiting_the_message_arrives_in_a_later_step():
    slow = FakeLLMServer(delay=0.4)
    try:
        env = amongus_v1.parallel_env(num_players=4, max_cycles=300)
        w = LLMChatParallelWrapper(env, LLMChat(base_url=slow.url), agents=["player_0"])
        w.reset(seed=0)
        k, text, took = _first_message(env, w, pace=0.02)
        assert k is not None and k > 1 and text == REPLY and took < 0.3   # the steps never waited for the model
        env.close()
    finally:
        slow.close()


def test_rate_limit_and_failed_requests_are_not_retried_every_step(server):
    env = amongus_v1.parallel_env(num_players=4, max_cycles=300)
    w = LLMChatParallelWrapper(env, LLMChat(base_url=server.url), agents=["player_0"], wait_for_response=True)   # default: one message per chat window
    w.reset(seed=0)
    for _ in range(40):
        w.step({})
    assert len(server.requests) == 1 and w.speakers["player_0"].sent == [REPLY]
    server.requests.clear()
    w2 = LLMChatParallelWrapper(env, LLMChat(base_url=server.url), agents=["player_1"], wait_for_response=True, max_messages=3, min_gap_steps=10, delay_steps=5)
    w2.reset(seed=0)
    steps = []
    for k in range(60):
        n = len(server.requests)
        w2.step({})
        if len(server.requests) > n:
            steps.append(k)
    assert len(steps) == 3 and all(b - a >= 10 for a, b in zip(steps, steps[1:])) and steps[0] >= 4
    broken = FakeLLMServer(status=500)
    try:
        w3 = LLMChatParallelWrapper(env, LLMChat(base_url=broken.url), agents=["player_2"], wait_for_response=True)
        w3.reset(seed=0)
        for _ in range(30):
            w3.step({})
        assert len(broken.requests) == 1 and w3.speakers["player_2"].sent == []
    finally:
        broken.close()
    env.close()


def test_unreachable_server_never_breaks_the_match():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=40)
    w = LLMChatParallelWrapper(env, LLMChat(base_url=f"http://127.0.0.1:{free_port()}", timeout=0.5), wait_for_response=True)
    w.reset(seed=0)
    steps = 0
    while env.agents:
        w.step({})
        steps += 1
    assert steps > 0 and all(not sp.sent for sp in w.speakers.values())
    env.close()


def test_a_reply_that_comes_after_the_chat_closed_is_dropped():
    slow = FakeLLMServer(delay=0.3)
    try:
        env, obs, infos = make_env(4)
        sp = LLMSpeaker(LLMChat(base_url=slow.url), env.layout, 0)
        sp.observe(obs["player_0"], infos["player_0"])
        assert sp.pending
        closed = dict(obs["player_0"], action_mask=dict(obs["player_0"]["action_mask"], chat=np.zeros(1, np.int8)))
        sp.observe(closed, {})
        time.sleep(0.6)
        assert sp.take() == "" and sp.dropped == 1 and not sp.pending and sp.sent == []
        env.close()
    finally:
        slow.close()


# ---------------------------------------------------------------- scripted bots
def _crew(env):
    for p in env._state["players"]:
        p["alive"], p["role"], p["role_type"] = True, "crew", "Crewmate"


def test_playerbot_speaks_through_the_model_in_meetings(server):
    env, _, infos = make_env(5)
    _crew(env)
    bot = PlayerBot(env.layout, seed=0, index=0, chat="llm", llm=LLMChat(base_url=server.url), llm_options={"wait_for_response": True})
    template = PlayerBot(env.layout, seed=0, index=0)                                                     # the default: its own lines
    assert template.chat_mode == "template" and template.speaker is None
    env._state["phase"] = "playing"
    for b in (bot, template):
        b.bind(map_size=env.map_size)
        assert b.act(env._observe("player_0"), infos["player_0"])["chat"] == "" and not server.requests   # the fake mod's open chat outside a meeting: the bot stays quiet
    meeting_state(env)
    said = [bot.act(env._observe("player_0"), {"chat": []})["chat"] for _ in range(80)]
    assert [s for s in said if s] == [REPLY] and len(server.requests) == 1                                # once per meeting, and none of its own lines
    own = [s for s in (template.act(env._observe("player_0"), {"chat": []})["chat"] for _ in range(80)) if s]
    assert own and REPLY not in own
    assert said.index(REPLY) > 0, "it takes its time before it speaks"
    env.close()


def test_playerbot_with_the_model_from_the_registry_and_without_a_model(server):
    env, _, _ = make_env(5)
    bot = make_bot("player:hard", env.layout, index=2, chat="llm", llm=LLMChat(base_url=server.url))
    assert bot.speaker is not None and bot.speaker.index == 2 and bot.level.name == "hard"
    with pytest.raises(ValueError):
        PlayerBot(env.layout, chat="llm")
    with pytest.raises(ValueError):
        PlayerBot(env.layout, chat="other")
    env.close()


def test_playerbot_forgets_the_models_chat_at_a_new_episode(server):
    env, _, _ = make_env(5)
    _crew(env)
    bot = PlayerBot(env.layout, seed=0, index=0, chat="llm", llm=LLMChat(base_url=server.url), llm_options={"wait_for_response": True})
    bot.bind(map_size=env.map_size)
    meeting_state(env)
    for episode in (1, 2):
        said = [bot.act(env._observe("player_0"), {"chat": [{"from": "player_1", "text": "hello"}] if k == 0 else []})["chat"] for k in range(60)]
        assert said.count(REPLY) == 1 and len(server.requests) == episode
        bot.reset()
        assert not bot.speaker._chat and not bot.speaker.pending
    env.close()


# ---------------------------------------------------------------- RL wrapper (Gymnasium)
def test_gymnasium_wrapper_fills_the_chat_and_the_policy_keeps_the_rest(server):
    env = LLMChatWrapper(amongus_v1.single_agent_env(num_players=4, max_cycles=100, bot="rule"), LLMChat(base_url=server.url), wait_for_response=True)
    obs, info = env.reset(seed=0)
    action = env.action_space.sample()
    action["chat"] = "policy text"
    action["move"] = 3
    seen = []
    for _ in range(5):
        obs, _, term, trunc, info = env.step(action)
        seen += [m["text"] for m in info.get("chat", []) if m["from"] == "player_0"]
    assert seen == [REPLY]                                         # the model's one message; the policy's text never went out
    assert env.speaker.sent == [REPLY] and len(server.requests) == 1
    with pytest.raises(TypeError):
        LLMChatWrapper(__import__("gymnasium").make("CartPole-v1"))
    env.close()
