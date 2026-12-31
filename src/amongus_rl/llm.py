"""Chat through a language model (LLM): the `chat` action written by a local model, for an RL agent or a scripted bot.

Three pieces, standard library only (no new dependency):

- `LLMChat`: the client. It talks to Ollama's native API (`backend="ollama"`, `/api/chat`, default `http://127.0.0.1:11434`) or to any OpenAI-compatible server
  (`backend="openai"`, `/v1/chat/completions`: LM Studio, llama.cpp's server, vLLM...). Errors never reach the environment: a failed, slow or unreachable server
  logs one warning and the player simply says nothing.
- `LLMSpeaker`: one player's voice. It reads that player's own observation and `infos` every step, keeps the chat it has read and a short memory of what it saw, and
  decides when to ask the model (rate limit: at most `max_messages` per meeting) and when the reply goes into the action (`wait_for_response`).
- `LLMChatWrapper` (Gymnasium, single agent) and `LLMChatParallelWrapper` (PettingZoo parallel): fill `action["chat"]` from the model for the chosen agents while the policy
  chooses everything else. Scripted bots use the same speaker: `PlayerBot(..., chat="llm", llm=LLMChat())`.

What the model is given comes ONLY from what the player can know: its observation (own role and team as the game tells it, alive or ghost, phase and meeting screen,
the players it sees now, its tasks) and its `infos` (the chat messages it can read, the display names), plus its own memory of earlier observations. Never the
environment's `state()` or another player's hidden data. `chat_view()` builds that view and `describe()` turns it into the prompt's text; both are public, so you can read
exactly what the model sees and replace either (`LLMSpeaker(prompt_builder=...)`).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import gymnasium as gym
import numpy as np

from . import protocol
from .botapi import Perceiver
from .layout import Layout

log = logging.getLogger(__name__)

BACKENDS = ("ollama", "openai")
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_BASE_URLS = {"ollama": "http://127.0.0.1:11434", "openai": "http://127.0.0.1:8080/v1"}

DEFAULT_SYSTEM_PROMPT = (
    "You are a player in a match of Among Us, typing in the game's text chat. "
    "Reply with ONE short chat message, like a real person would type it: casual, lowercase is fine, under 15 words, no emojis, no hashtags, no quotes around it. "
    "Never say you are an AI or a bot. Use only the facts you are given; do not invent sightings. "
    "If you are a crewmate, help find the impostor. If you are an impostor, never reveal it: blend in, deflect suspicion and never accuse a fellow impostor."
)


class LLMError(RuntimeError):
    """The model server failed, timed out or answered something unreadable."""


# ---------------------------------------------------------------- reply cleaning
_REPLACE = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " "}
_ALLOWED = frozenset(protocol.CHAT_CHARSET)


def sanitize(text: str, max_length: int = protocol.MAX_CHAT, name: str | None = None) -> str:
    """Turns a model's reply into a message the game accepts: one line, only characters of the `chat` action's charset, at most `max_length` characters.

    Joins the lines, drops a leading "Name:" the model may echo, quotes around the whole message and any character outside the charset (emojis, `@`, `#`...),
    collapses spaces and cuts at a word boundary when it is too long. Returns "" when nothing is left (the player then sends nothing)."""
    if not text:
        return ""
    s = "".join(_REPLACE.get(c, c) for c in str(text))
    s = " ".join(s.split())                                    # one line, single spaces
    if name:
        s = re.sub(rf"^\s*{re.escape(name)}\s*:\s*", "", s, flags=re.I)
    s = "".join(c for c in s if c in _ALLOWED)
    s = " ".join(s.split())
    while len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1].strip()
    if len(s) > max_length:
        cut = s[:max_length]
        space = cut.rfind(" ")
        s = cut[:space] if space >= max_length * 0.6 else cut
        s = s.rstrip(" ,;:-")
    return s.strip()


# ---------------------------------------------------------------- client
class LLMChat:
    """Client for a local language model server. One instance can serve many players (the requests run in their own threads).

    `backend`: `"ollama"` (native `/api/chat`) or `"openai"` (any OpenAI-compatible `/v1/chat/completions`). `base_url` defaults to Ollama's `http://127.0.0.1:11434` or, for
    `openai`, `http://127.0.0.1:8080/v1` (llama.cpp's server; LM Studio uses port 1234, vLLM 8000). `timeout` (s) bounds every request; `temperature` and `max_tokens` go to the
    model; `system_prompt` replaces `DEFAULT_SYSTEM_PROMPT`; `api_key` is sent as a bearer token to `openai` servers that ask for one (default: the `AMONGUSRL_LLM_API_KEY`
    environment variable, if set). `options` are extra fields for Ollama's `options` (or the OpenAI request body)."""

    def __init__(self, model: str = DEFAULT_MODEL, backend: str = "ollama", base_url: str | None = None, timeout: float = 15.0, temperature: float = 0.8, max_tokens: int = 60,
                 system_prompt: str | None = None, api_key: str | None = None, options: dict[str, Any] | None = None):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.model, self.backend = model, backend
        self.base_url = (base_url or DEFAULT_BASE_URLS[backend]).rstrip("/")
        self.timeout, self.temperature, self.max_tokens = float(timeout), float(temperature), int(max_tokens)
        self.system_prompt = DEFAULT_SYSTEM_PROMPT if system_prompt is None else system_prompt
        self.api_key = api_key if api_key is not None else os.environ.get("AMONGUSRL_LLM_API_KEY")   # not OPENAI_API_KEY: that key must not reach a local or third-party server by accident
        self.options = dict(options or {})
        self._warned = False
        self._lock = threading.Lock()

    @property
    def url(self) -> str:
        """The endpoint the requests go to."""
        if self.backend == "ollama":
            return f"{self.base_url}/api/chat"
        return f"{self.base_url}/chat/completions" if self.base_url.endswith("/v1") else f"{self.base_url}/v1/chat/completions"

    def _payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if self.backend == "ollama":
            return {"model": self.model, "messages": messages, "stream": False, "options": {"temperature": self.temperature, "num_predict": self.max_tokens, **self.options}}
        return {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens, "stream": False, **self.options}

    def complete(self, messages: list[dict[str, str]], timeout: float | None = None) -> str:
        """Sends a chat request and returns the model's raw text. Blocks; raises `LLMError` on any failure (use `ask` for the never-failing version)."""
        headers = {"Content-Type": "application/json"}
        if self.backend == "openai" and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(self._payload(messages)).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout if timeout is None else timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:     # unreachable, refused, timeout, HTTP error, bad JSON
            raise LLMError(f"{self.backend} server at {self.url}: {exc}") from exc
        try:
            if self.backend == "ollama":
                return str(body["message"]["content"])
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected reply from {self.url}: {str(body)[:200]}") from exc

    def ask(self, messages: list[dict[str, str]], timeout: float | None = None) -> str:
        """Like `complete`, but never raises: on a failure it logs a warning (once per client) and returns ""."""
        try:
            return self.complete(messages, timeout)
        except Exception as exc:  # noqa: BLE001 - the chat must never bring the environment down
            self._warn(exc)
            return ""

    def _warn(self, exc: Exception) -> None:
        with self._lock:
            if self._warned:
                return
            self._warned = True
        log.warning("LLM chat disabled for this request (%s); the player sends no message. Further errors are not logged.", exc)

    def warmup(self, timeout: float = 120.0) -> bool:
        """Loads the model on the server with a tiny request (the first one can take several seconds). Returns whether it answered. Optional."""
        try:
            self.complete([{"role": "user", "content": "hi"}], timeout=timeout)
            return True
        except LLMError as exc:
            self._warn(exc)
            return False


class _Request:
    """One request running in a background (daemon) thread."""

    def __init__(self, llm: LLMChat, messages: list[dict[str, str]], window: int, step: int):
        self.window, self.step, self.messages = window, step, messages
        self.text = ""
        self.started = time.perf_counter()
        self.latency: float | None = None
        self._done = threading.Event()
        self._llm = llm
        threading.Thread(target=self._run, daemon=True, name="llm-chat").start()

    def _run(self) -> None:
        try:
            self.text = self._llm.ask(self.messages)
        finally:
            self.latency = time.perf_counter() - self.started
            self._done.set()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float) -> bool:
        return self._done.wait(max(timeout, 0.0))


# ---------------------------------------------------------------- what the model is given
@dataclass
class ChatView:
    """Everything the model is told about the match, from ONE player's point of view. Built by `chat_view()` from that player's observation and `infos` only."""
    name: str                                   # the player's display name
    team: str                                   # "crewmate" or "impostor", as the game tells the player
    role: str                                   # the game's role type (Crewmate, Engineer, Shapeshifter...), "" if unknown
    alive: bool
    phase: str                                  # "lobby", "playing", "meeting", "ended" or "none"
    meeting_state: str = "none"                 # "discussion", "voting", "results" or "none"
    reporter: str | None = None                 # who called the meeting (the meeting screen shows it)
    dead: list[str] = field(default_factory=list)          # dead players, as the meeting screen shows them
    voted: list[str] = field(default_factory=list)         # who has already voted (the vote sticker is public)
    result: str | None = None                   # the last vote's result, if the screen shows it
    visible: list[str] = field(default_factory=list)       # living players this player sees now
    bodies_in_sight: int = 0
    teammates: list[str] = field(default_factory=list)     # fellow impostors (the game tells impostors who they are)
    tasks: tuple[int, int] | None = None        # (done, total) of the player's own task list; None for an impostor (its tasks are fake)
    chat: list[tuple[str, str]] = field(default_factory=list)   # (sender name, text) of the messages this player has read, oldest first
    memory: list[str] = field(default_factory=list)            # notes from this player's own earlier observations, oldest first
    players: list[str] = field(default_factory=list)           # every player's display name


def _names(info: dict[str, Any] | None, n: int) -> list[str]:
    names = list((info or {}).get("names") or [])
    return [str(names[k]) if k < len(names) else f"player_{k}" for k in range(n)]


def _name_of(sender: Any, names: Sequence[str]) -> str:
    m = re.fullmatch(r"player_(\d+)", str(sender))
    k = int(m.group(1)) if m else -1
    return names[k] if 0 <= k < len(names) else str(sender)


def chat_view(obs: dict[str, np.ndarray], info: dict[str, Any] | None, layout: Layout, index: int, chat: Sequence[tuple[str, str]] = (), memory: Sequence[str] = (),
              names: Sequence[str] | None = None) -> ChatView:
    """What the model is given about player `index`, decoded from that player's own observation `obs` (and `info` for the display names). `chat` and `memory` are the
    messages it has read and its own notes, kept by `LLMSpeaker`. Nothing else is read: not the environment's state, not another player's observation."""
    p = Perceiver(layout, 1.0)(obs, info, step=0, index=index)
    n = layout.num_players
    names = list(names) if names else _names(info, n)
    role = next((r for r in protocol.ROLE_TYPES if p.me.get(f"role_{r}", 0.0) > 0.5), "")
    view = ChatView(name=names[index], team="impostor" if p.is_impostor else "crewmate", role=role, alive=p.alive, phase=p.phase, chat=list(chat), memory=list(memory), players=names)
    view.visible = [names[o.index] for o in p.others if o.visible and o.alive and p.phase != "meeting"]
    view.bodies_in_sight = len(p.bodies) if p.phase == "playing" else 0
    view.teammates = [names[o.index] for o in p.others if o.teammate]
    if not p.is_impostor and p.tasks:
        view.tasks = (sum(t.done for t in p.tasks), len(p.tasks))
    m = p.meeting
    if m is not None:
        if m.active:
            view.meeting_state = m.state
            view.reporter = names[m.reporter] if 0 <= m.reporter < n else None
            view.dead = [names[k] for k in range(n) if m.dead[k]]
            view.voted = [names[k] for k in range(n) if m.voted[k]]
        if m.revealed:
            view.result = _result(m, names)
    return view


def _result(m: Any, names: Sequence[str]) -> str:
    if m.tie or m.ejected < 0:
        return "nobody was ejected" + (" (tie)" if m.tie else "")
    out = f"{names[m.ejected]} was ejected"
    if m.impostor_known:
        out += " and WAS an impostor" if m.ejected_impostor else " and was NOT an impostor"
    return out + (" (previous meeting)" if m.last else "")


def describe(view: ChatView) -> str:
    """The text the model receives (the user message), written from `view`. Replace it with `LLMSpeaker(prompt_builder=...)` to change the prompt."""
    lines = [f"You are {view.name}."]
    if view.team == "impostor":
        team = "You are an IMPOSTOR" + (f" (role: {view.role})" if view.role and view.role not in ("Impostor", "ImpostorGhost") else "") + "."
        team += f" Your fellow impostor(s): {', '.join(view.teammates)}." if view.teammates else ""
    else:
        team = "You are a crewmate" + (f" (role: {view.role})" if view.role and view.role not in ("Crewmate", "CrewmateGhost") else "") + ". You do not know who the impostor is."
    lines.append(team)
    lines.append("You are alive." if view.alive else "You are DEAD (a ghost): only other ghosts can read what you write.")
    lines.append(f"Players in the match: {', '.join(view.players)}.")
    if view.phase == "meeting" or view.meeting_state != "none":
        meet = "A meeting is on" + (f", called by {view.reporter}" if view.reporter else "") + (f" ({view.meeting_state})" if view.meeting_state != "none" else "") + "."
        lines.append(meet)
        if view.dead:
            lines.append(f"Dead players: {', '.join(view.dead)}.")
        if view.voted:
            lines.append(f"Already voted: {', '.join(view.voted)}.")
    else:
        lines.append(f"Game phase: {view.phase}.")
    if view.result:
        lines.append(f"Vote result: {view.result}.")
    if view.visible:
        lines.append(f"You can see right now: {', '.join(view.visible)}.")
    if view.bodies_in_sight:
        lines.append(f"You see {view.bodies_in_sight} dead body(ies) right now.")
    if view.tasks:
        lines.append(f"Your tasks: {view.tasks[0]} of {view.tasks[1]} done.")
    if view.memory:
        lines.append("What you remember:")
        lines += [f"- {m}" for m in view.memory]
    if view.chat:
        lines.append("Chat so far:")
        lines += [f"{who}: {text}" for who, text in view.chat]
    else:
        lines.append("Nobody has written in the chat yet.")
    lines.append(f"Write your next chat message as {view.name} (just the message text).")
    return "\n".join(lines)


# ---------------------------------------------------------------- one player's voice
class LLMSpeaker:
    """One player's chat through the model. Call `observe(obs, info)` with every observation of that player, and put `take()` in the action's `chat` of the next step.

    - `wait_for_response=False` (default): the request starts when the chat is allowed and runs in the background; the reply goes into the action of a LATER step when
      it is ready, like a person typing. If the chat closed meanwhile (or a new meeting began), the reply is dropped.
    - `wait_for_response=True`: `take()` waits for the reply (up to the client's timeout) and sends it in that same step.
    - Rate limit: at most `max_messages` requests per chat window (a meeting, or a stretch of open chat outside meetings, e.g. a ghost's), at least `min_gap_steps` apart;
      `delay_steps` waits that many steps after the window opens before asking (to read what others wrote first). A failed request counts too, so a dead server is
      asked once per window, not every step.
    - `auto=True`: `observe` starts the requests by itself when the rules allow; `auto=False`: only `request()` starts one (the scripted bots decide when to talk).
    - `history`: chat messages kept for the prompt; `memory`: notes kept from the player's own earlier observations (0 turns the memory off).
    - `prompt_builder(view) -> str` replaces `describe` (the user message); the client's `system_prompt` stays the system message.
    """

    def __init__(self, llm: LLMChat, layout: Layout, index: int, *, wait_for_response: bool = False, max_messages: int = 1, min_gap_steps: int = 30, delay_steps: int = 0,
                 history: int = 15, memory: int = 10, auto: bool = True, prompt_builder: Callable[[ChatView], str] | None = None):
        self.llm, self.layout, self.index = llm, layout, int(index)
        self.wait_for_response = bool(wait_for_response)
        self.max_messages, self.min_gap_steps, self.delay_steps = int(max_messages), int(min_gap_steps), int(delay_steps)
        self.auto = bool(auto)
        self.prompt_builder = prompt_builder or describe
        self._history_len, self._memory_len = int(history), int(memory)
        self.latencies: list[float] = []     # seconds per answered request
        self.sent: list[str] = []            # messages put into actions
        self.dropped = 0                     # replies that arrived after the chat closed
        self.reset()

    def reset(self) -> None:
        """Forgets the chat, the memory and any request in flight (call it at the start of an episode)."""
        self._chat: deque[tuple[str, str]] = deque(maxlen=max(self._history_len, 1))
        self._memory: deque[str] = deque(maxlen=max(self._memory_len, 1))
        self._obs: dict[str, Any] | None = None
        self._info: dict[str, Any] = {}
        self._names: list[str] | None = None
        self._pending: _Request | None = None
        self._step = 0
        self._open = False
        self._meeting = False
        self._window = 0
        self._window_start = 0
        self._attempts = 0
        self._last_request = -(10 ** 9)
        self._seen: set[str] = set()
        self._bodies = 0
        self._alive = True
        self._result: str | None = None

    # ---- input
    def observe(self, obs: dict[str, Any], info: dict[str, Any] | None = None) -> None:
        """Reads the player's observation and infos of this step: the chat it can read, its memory, the chat window; with `auto`, may start a request."""
        info = info or {}
        self._step += 1
        self._obs, self._info = obs, info
        n = self.layout.num_players
        if info.get("names"):
            self._names = _names(info, n)
        names = self._names or _names(None, n)
        for m in info.get("chat") or []:
            text = str(m.get("text", "")).strip()
            if text:
                self._chat.append((_name_of(m.get("from"), names), text))
        view = chat_view(obs, info, self.layout, self.index, names=names)
        if self._memory_len > 0:
            self._remember(view)
        open_ = bool(np.asarray(obs["action_mask"]["chat"]).reshape(-1)[0])
        meeting = view.phase == "meeting" or view.meeting_state != "none"
        if open_ and (not self._open or meeting != self._meeting):    # a new chat window: the chat opened, or a meeting began/ended while it stayed open
            self._window += 1
            self._window_start, self._attempts = self._step, 0
        self._open, self._meeting = open_, meeting
        if self.auto:
            self.request()

    def _remember(self, view: ChatView) -> None:
        """Short notes of what this player itself observed: who it saw, bodies it saw (and who was in sight), its death, meetings and results."""
        mem, step = self._memory, self._step
        if self._alive and not view.alive:
            mem.append(f"[step {step}] you died; you are a ghost now")
        self._alive = view.alive
        if view.phase == "playing" and view.alive:
            seen = set(view.visible)
            new = seen - self._seen
            if new:                                                    # someone came into sight (not every flicker of who is in view)
                mem.append(f"[step {step}] you saw {', '.join(sorted(new))}" + (f" (also in sight: {', '.join(sorted(seen - new))})" if seen - new else ""))
            self._seen = seen
            if view.bodies_in_sight > self._bodies:
                mem.append(f"[step {step}] you saw a dead body" + (f"; in sight: {', '.join(sorted(seen))}" if seen else "; nobody else in sight"))
            self._bodies = view.bodies_in_sight
        if view.phase == "meeting" and not self._meeting:
            mem.append(f"[step {step}] a meeting started" + (f", called by {view.reporter}" if view.reporter else ""))
        if view.result and view.result != self._result:
            mem.append(f"[step {step}] {view.result}")
        self._result = view.result

    # ---- what the model is given
    def view(self) -> ChatView:
        """The current `ChatView` (what the model would be given now)."""
        if self._obs is None:
            raise RuntimeError("call observe() first")
        return chat_view(self._obs, self._info, self.layout, self.index, list(self._chat), list(self._memory) if self._memory_len > 0 else [], names=self._names)

    def messages(self) -> list[dict[str, str]]:
        """The request the model gets now: the client's system prompt and the user message built from `view()`."""
        out = [{"role": "system", "content": self.llm.system_prompt}] if self.llm.system_prompt else []
        return out + [{"role": "user", "content": self.prompt_builder(self.view())}]

    # ---- requests
    @property
    def can_request(self) -> bool:
        """The chat is open, nothing is in flight and the rate limit allows another request now."""
        return (self._obs is not None and self._open and self._pending is None and self._attempts < self.max_messages
                and self._step - self._window_start >= self.delay_steps and self._step - self._last_request >= self.min_gap_steps)

    def request(self) -> bool:
        """Starts a request if `can_request`; returns whether it did."""
        if not self.can_request:
            return False
        self._attempts += 1
        self._last_request = self._step
        self._pending = _Request(self.llm, self.messages(), self._window, self._step)
        return True

    @property
    def pending(self) -> bool:
        """A request is in flight (or answered and not yet taken)."""
        return self._pending is not None

    def take(self) -> str:
        """The text for the `chat` part of the action being built: the model's reply when it is ready (with `wait_for_response`, after waiting for it), "" otherwise."""
        req = self._pending
        if req is None:
            return ""
        if not self._open or req.window != self._window:      # the chat closed (or the meeting changed): a late reply is not sent
            self._pending = None
            self.dropped += int(req.done and bool(req.text))
            return ""
        if self.wait_for_response:
            req.wait(self.llm.timeout + 1.0)
        if not req.done:
            return ""
        self._pending = None
        if req.latency is not None and req.text:
            self.latencies.append(req.latency)
        names = self._names or _names(None, self.layout.num_players)
        text = sanitize(req.text, name=names[self.index] if 0 <= self.index < len(names) else None)
        if text:
            self.sent.append(text)
        return text


# ---------------------------------------------------------------- wrappers for the environments
def _fill(action: Any, text: str) -> Any:
    if isinstance(action, dict):
        return dict(action, chat=text)
    return action


class LLMChatWrapper(gym.Wrapper):
    """Gymnasium wrapper for the single-agent environment (`amongus_v1.single_agent_env`): the model writes the controlled player's `chat`, the policy chooses everything else.

    The model owns the chat part: whatever the policy put in `action["chat"]` is replaced (by "" when the model has nothing to say). The keyword arguments go to `LLMSpeaker`
    (`wait_for_response`, `max_messages`, `min_gap_steps`, `delay_steps`...). `self.speaker` is the player's speaker (its `sent`, `latencies`, `view()`)."""

    def __init__(self, env: Any, llm: LLMChat | None = None, **speaker_kwargs: Any):
        super().__init__(env)
        base = env.unwrapped
        par = getattr(base, "env", None)
        if par is None or not hasattr(par, "layout") or not hasattr(base, "agent"):
            raise TypeError("LLMChatWrapper needs the amongus_v1 single-agent environment (amongus_v1.single_agent_env)")
        self.llm = llm or LLMChat()
        self.speaker = LLMSpeaker(self.llm, par.layout, par.possible_agents.index(base.agent), **speaker_kwargs)

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        self.speaker.reset()
        self.speaker.observe(obs, info)
        return obs, info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(_fill(action, self.speaker.take()))
        self.speaker.observe(obs, info)
        return obs, reward, terminated, truncated, info


class LLMChatParallelWrapper:
    """The same for the PettingZoo parallel environment: the model writes the `chat` of the agents in `agents` (default: all), the policies choose the rest.
    Everything else is the wrapped environment's (attributes are forwarded). `self.speakers[agent]` is each agent's speaker. With `wait_for_response=True` the agents'
    requests run at the same time and the step waits for all of them."""

    def __init__(self, env: Any, llm: LLMChat | None = None, agents: Sequence[str] | None = None, **speaker_kwargs: Any):
        self.env = env
        self.llm = llm or LLMChat()
        chosen = list(agents) if agents is not None else list(env.possible_agents)
        unknown = set(chosen) - set(env.possible_agents)
        if unknown:
            raise ValueError(f"unknown agents: {sorted(unknown)}")
        self.speakers = {a: LLMSpeaker(self.llm, env.layout, env.possible_agents.index(a), **speaker_kwargs) for a in chosen}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        observations, infos = self.env.reset(seed=seed, options=options)
        for a, sp in self.speakers.items():
            sp.reset()
            if a in observations:
                sp.observe(observations[a], infos.get(a))
        return observations, infos

    def step(self, actions: dict[str, Any]):
        actions = dict(actions)
        for a, sp in self.speakers.items():
            if a in self.env.agents:
                actions[a] = _fill(actions.get(a) or self.env.actions.noop(), sp.take())
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        for a, sp in self.speakers.items():
            if a in observations:
                sp.observe(observations[a], infos.get(a))
        return observations, rewards, terminations, truncations, infos


__all__ = ["BACKENDS", "DEFAULT_MODEL", "DEFAULT_SYSTEM_PROMPT", "ChatView", "LLMChat", "LLMChatParallelWrapper", "LLMChatWrapper", "LLMError", "LLMSpeaker", "chat_view", "describe", "sanitize"]
