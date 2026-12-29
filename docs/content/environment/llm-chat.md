# LLM chat

The `chat` action is free text, which a policy network is poor at writing. This page covers `amongus_rl.llm`: a local language model (LLM) writes the chat messages of
an RL agent or of a scripted bot, while the policy or the bot still chooses everything else. It uses only Python's standard library, so it adds no dependency.

- It talks to [Ollama](https://ollama.com) or to any server with an OpenAI-compatible API (LM Studio, the llama.cpp server, vLLM).
- The model is told only what that player can know. It never sees the environment's `state()` or another player's hidden data.
- A slow, failing or missing server never stops the environment: the player just says nothing.

<video src="/media/llm-meeting.mp4" poster="/media/llm-meeting.webp" controls muted playsinline preload="none"></video>

*An emergency meeting in the real game. The seven players are named Qwen 1 to Qwen 7, and each writes its own messages through a local model
(`qwen2.5:7b` on Ollama), reading the chat so far. For this video the system prompt was changed so they know they are all LLMs and joke about it (the
default prompt plays it straight), and each message gets a random AI theme. `player_0` opens the chat by clicking its icon; the game is frozen while the model
writes (`wait_for_response=True`), and each new message is held on screen for 1.5 s so it can be read. The votes come from scripted bots.*

## Install a local model

Install Ollama (see its website for your platform), then pull a small model. `qwen2.5:3b` is the default; any chat model works.

```bash
ollama pull qwen2.5:3b
ollama serve          # if it is not already running as a service; it listens on http://127.0.0.1:11434
```

Then run the example on the fake mod, with no game needed:

```bash
uv run python examples/llm_chat.py
```

It plays a match with scripted bots and prints the chat. The main options are `--level` (the bots' level: `easy`, `normal` or `hard`), `--model`, `--backend`, `--base-url`, `--timeout`, `--wait-for-response`, `--agents`, and
`--game window|small|offscreen|headless --port` to use the real game; `--help` lists them all.

## Give an RL agent a voice

Wrap the environment. The model fills `action["chat"]` of the chosen agents, and the policy's actions keep everything else. The model owns the chat part: whatever the
policy put in `chat` is replaced, by `""` when the model has nothing to send.

```python
from amongus_rl import amongus_v1
from amongus_rl.llm import LLMChat, LLMChatParallelWrapper, LLMChatWrapper

llm = LLMChat()   # Ollama at http://127.0.0.1:11434, model qwen2.5:3b

# Gymnasium (one controlled player)
env = LLMChatWrapper(amongus_v1.single_agent_env(num_players=5), llm)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample(mask=obs["action_mask"]))

# PettingZoo parallel (the model speaks for the agents you list; default: all)
penv = LLMChatParallelWrapper(amongus_v1.parallel_env(num_players=5), llm, agents=["player_0", "player_1"])
observations, infos = penv.reset(seed=0)
```

`env.speaker` (or `penv.speakers[agent]`) is the agent's `LLMSpeaker`. Its `sent` list holds the messages sent so far, `latencies` the seconds each reply took, and
`view()` what the model would be given now. The keyword arguments after `llm` go to `LLMSpeaker`; see [Timing](#timing-wait_for_response) and [Rate limit](#rate-limit).

## Let a scripted bot talk

`PlayerBot` speaks with [fixed lines](../bots/bots.md#what-it-says) by default. With `chat="llm"`, the model writes the message instead, when it is the bot's turn to speak in a
meeting: once per meeting, unless you raise `max_messages`. The bot still decides everything else, its vote included, so what the model says and how the bot votes may differ.

```python
from amongus_rl import amongus_v1
from amongus_rl.botapi import make_bot
from amongus_rl.llm import LLMChat
from amongus_rl.playerbot import PlayerBot

env = amongus_v1.parallel_env(num_players=5)
llm = LLMChat()
bot = PlayerBot(env.layout, seed=0, skill="hard", index=3, chat="llm", llm=llm, llm_options={"wait_for_response": True})
bot = make_bot("player:hard", env.layout, index=3, chat="llm", llm=llm)      # the same through the registry
```

Pass `info` to `bot.act(obs, info)`: it carries the chat the bot has read and the players' names. The other bots read the model's messages too: they
understand accusations and sightings written in plain words. One `LLMChat` can serve every bot and agent at once.

## What the model sees

`chat_view(obs, info, layout, index)` decodes one player's observation into a `ChatView`. `describe(view)` writes that view as the prompt's text. Both are public, so you
can print exactly what the model gets (`speaker.messages()`) or replace the text with `LLMSpeaker(prompt_builder=my_function)`.

The view holds:

- your display name, your team and role as the game tells you (an impostor also learns its fellow impostors, as in the game), and whether you are alive or a ghost;
- the phase and, in a meeting, who called it, who is dead and who has voted, as the meeting screen shows; the last vote's result;
- the living players you see right now, bodies in sight and your own task progress (crewmates only);
- the chat messages you have read (`infos[agent]["chat"]`; a ghost's messages reach only ghosts) and a short memory of your own earlier observations: who came into
  sight, bodies you saw and who was near them, your death, meetings and results.

Nothing else is read. A crewmate's prompt is identical in two matches that differ only in who the impostor is or where the unseen players are; a test checks this.

The system message is `DEFAULT_SYSTEM_PROMPT`: write one short, casual message, never reveal you are an AI, do not invent sightings and, as an impostor, blend in.
Replace it with `LLMChat(system_prompt=...)`.

Before it is sent, the reply is cleaned to the game's limits. It is cut to one line, quotes and an echoed `Name:` are removed, and characters outside the `chat`
action's character set (emojis, `@`, `#`...) are dropped. Then it is cut to 100 characters at a word boundary. An empty result sends nothing.

## Timing: `wait_for_response`

Requests run in a background thread. The request starts in the step where the chat opens (or where the bot decides to speak).

| `wait_for_response` | What happens |
|---|---|
| `False` (default) | The steps go on. The reply goes into the action of a later step when it is ready, like a person typing. If the chat closed or a new meeting started meanwhile, the reply is dropped (`speaker.dropped`). |
| `True` | The next step waits for the reply (up to the client's `timeout`) and sends it in that step. |

How this plays with the environment's [time modes](../running/time.md):

- **Strict mode (the default):** the game is frozen between steps. With `True`, waiting costs no game time, so the message lands at the same game moment however slow
  the model is: reproducible, and the right choice for training and evaluation. With `False`, the steps keep coming while the model thinks. If the environment steps
  much faster than real time, many game seconds pass before the reply, and a meeting's discussion can end first.
- **Realtime (`realtime=True`):** the game keeps running. `False` behaves like a person typing. `True` would stall your loop while the game runs on, so use
  `False`.

With a 3B model on a CPU, a reply takes a few seconds. The first request also loads the model, so call `llm.warmup()` first.

## Rate limit

The model is not asked every step. `LLMSpeaker` options:

| Option | Default | Meaning |
|---|---|---|
| `max_messages` | `1` | requests per chat window: one meeting, or one stretch of open chat outside meetings (for example a ghost's) |
| `min_gap_steps` | `30` | steps between two requests of the same window |
| `delay_steps` | `0` | steps to wait after the window opens before asking (to read what others wrote first) |
| `history` | `15` | chat messages kept for the prompt |
| `memory` | `10` | notes kept from the player's own observations (`0` turns the memory off) |
| `wait_for_response` | `False` | see above |

A failed request counts as one of the window's requests. A dead server is asked once per window, not every step, and the client logs a single warning.

## Other servers

`LLMChat(backend="openai")` speaks the OpenAI-compatible `/v1/chat/completions` API. Point `base_url` at your server, with or without the trailing `/v1`:

| Server | Usual `base_url` |
|---|---|
| llama.cpp server (`llama-server`) | `http://127.0.0.1:8080/v1` (the default for `backend="openai"`) |
| LM Studio | `http://127.0.0.1:1234/v1` |
| vLLM | `http://127.0.0.1:8000/v1` |
| Ollama's compatible endpoint | `http://127.0.0.1:11434/v1` |

```python
llm = LLMChat(model="my-model", backend="openai", base_url="http://127.0.0.1:1234/v1", timeout=20, temperature=0.7, max_tokens=60)
```

If the server asks for a key, pass `api_key=` (or set `AMONGUSRL_LLM_API_KEY`). It is sent as a bearer token to `base_url`. `OPENAI_API_KEY` is not read, so that key never reaches another server by accident. Other `LLMChat` arguments: `timeout` (seconds per request,
default 15), `temperature` (0.8), `max_tokens` (60), `system_prompt`, `options` (extra fields for the request).

## Limits

- Small models write poorly. They invent things, misread the situation and sometimes guess a gender from a name. The prompt asks them not to make up sightings, but nothing
  enforces it. A larger model writes better and answers more slowly.
- The game's limit is 100 characters per message, and the character set is restricted; longer or exotic replies are cut or cleaned.
- The model is not part of what the policy learns. To the environment, its text is just the `chat` part of the action.
- The fake mod has no meetings by default, and its chat is always open while playing, so there the whole match is one chat window.
- Use it only in Local/Practice mode or on private servers; see [Responsible use](../project/responsible-use.md).
