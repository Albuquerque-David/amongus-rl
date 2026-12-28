# Bots

Scripted bots play the players your agent does not control: as opponents, as teammates, as teachers or as baselines. This page covers the built-in bots, the bot API
for writing your own (`BotAI`, `Percept`, `Act`), the two leagues, [`PlayerBot`](#playerbot), the difficulty levels, the registry (`make_bot`, `register_bot`) and how to compare bots
(`evaluate`, `scripts/run_matches.py`, `scripts/npc_match.py`).

> **Note:** bots are for Local/Practice mode and local or private servers only. Never use them against the official servers. See
> [Responsible use](../project/responsible-use.md).

## Built-in bots

| Name | Class | League | What it does |
|---|---|---|---|
| `random` | `RandomBot` | observation | a valid random movement; each valid button with probability 0.3; a click at a random spot half the time an interface is open; rarely a chat phrase; random assisted choices |
| `rule` | `RuleBot` | observation | walks in one direction and turns now and then; presses `kill`, `report` and `use` whenever they are valid; closes any open interface; as impostor, chases the nearest visible crewmate |
| `player` | `PlayerBot` | observation | plays the normal game in both roles: does its tasks or pretends to, remembers what it saw, talks, votes on evidence, sabotages for a reason; three [levels](#playerbot) |
| `task` | `TaskBot` | privileged | walks the map to its tasks and does them (it reads the environment's task list); as impostor, roams, chases whoever it sees and kills. No difficulty levels |
| `smart` | `SmartBot` | observation | plays both roles from the observation alone, with meetings, chat, suspicion, sabotage and sabotage repairs; five [difficulty levels](#difficulty-levels) |

`rule`, `task` and `smart` never report a body as impostors, not even their own kill: the crew has to find it. Crewmate bots report bodies in reach.

`TaskBot` in more detail:

- Crewmate: among the 4 pending tasks nearest in a straight line, it takes the one with the shortest walking path, walks there obeying the console's use rules (range,
  walls, "from below only"), presses `use` and stands still until the task advances. With no task left it roams.
- Ghost: flies straight to its consoles (a ghost goes through walls).
- In a meeting it skips the vote (with assistance).
- `TaskBot.kill_enabled = False` (a class attribute) makes impostors peaceful.
- Without map geometry or a task list it behaves like `RuleBot`.

> **Note:** the built-in bots do not use the mouse on purpose (`random` only clicks at random spots). Run them at the `assisted` level (see [Assistance](../environment/assistance.md)): at the `human` level they cannot
> finish a task, vote or sabotage, because those need clicks.

## Using bots in a match

`make_bot` builds a registered bot; `bind` gives it the map geometry so it can walk to a place (see [Map and navigation](../environment/map-and-navigation.md)).
`PlayerBot` and the bots built on `BotAI` (`smart` and your own) take `act(obs, info)`, because `info` carries the chat and the players' names; the simple bots take `act(obs)`.

```python
from amongus_rl import amongus_v1
from amongus_rl.assist import AssistConfig
from amongus_rl.botapi import make_bot
from amongus_rl.mapgeo import MapGeometry

env = amongus_v1.parallel_env(num_players=7, mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld",
                              assist=AssistConfig.from_yaml("config/assist_tasks.yaml", "assisted"))
geometry = MapGeometry.load("Skeld")
obs, infos = env.reset(seed=0)                  # bind after the first reset: the map size comes from the mod
bots = {}
for i, agent in enumerate(env.possible_agents):
    bots[agent] = make_bot("player:normal", env.layout, seed=i, index=i)   # index = the bot's own player number
    bots[agent].bind(geometry=geometry, map_size=env.map_size)
while env.agents:
    actions = {a: bots[a].act(obs[a], infos.get(a)) for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

- Call `bot.reset()` on every bot before the next episode.
- `TaskBot` is bound differently, with its player's task list: `bot.bind(geometry, env.map_size, lambda a=agent: env.pending_tasks(a))`.
- Replace any entry of `actions` with your agent's action to play it against the bots.
- `single_agent_env(bot=...)` sets up the other players itself; it accepts `random`, `rule` and `task`.

## Writing a bot

Subclass `BotAI` and override `on_step`. It receives a decoded perception (`Percept`) and returns an action built with `Act`, so you never deal with the layout of the
observation vector.

```python
from amongus_rl import amongus_v1
from amongus_rl.botapi import Act, BotAI, Percept, make_bot, register_bot


class Reporter(BotAI):
    def on_step(self, p: Percept) -> Act:
        a = Act(self.spec)
        if p.can("report"):
            a.press("report")
        if p.meeting is not None and p.can_target(None):
            return a.vote(None)                 # skip the vote
        return a.move(3)                        # 3 = right


register_bot("reporter", Reporter, description="walks right, reports bodies, skips the vote")
env = amongus_v1.parallel_env(num_players=5)            # the fake mod
bot = make_bot("reporter:easy", env.layout, seed=0, index=0)
```

| Hook or attribute | What it is |
|---|---|
| `on_step(p)` | required: returns an `Act` (or an action `Dict`) |
| `on_start()` | called at construction and at every `reset()` |
| `league` | class attribute: `"observation"` (default) or `"privileged"` |
| `bind(geometry=..., map_size=...)` | hands over the map geometry, for `amongus_rl.mapgeo.Navigator` |
| `self.spec`, `self.layout`, `self.rng`, `self.index`, `self.skill`, `self.memory`, `self.geometry` | the action spec, the observation layout, a seeded NumPy generator, the player number, the difficulty level, what the bot remembers, the map geometry |

`BotAI.act` applies the level's reaction delay and mistakes to your movement after `on_step` (see [Difficulty levels](#difficulty-levels)).

### `Percept`

| Field or method | What it holds |
|---|---|
| `p.me` | the player's own fields as a dict (`x`, `y`, `alive`, `is_impostor`, `tasks_left`, `ph_playing`, `cd_kill`...; names as in the [full reference](../reference/spaces.md)) |
| `p.pos`, `p.phase`, `p.alive`, `p.is_impostor` | position in game units; `"lobby"`, `"playing"`, `"meeting"`, `"ended"`; alive; impostor |
| `p.others` | one `Other` per other player: `index`, `visible`, `dx`, `dy` (game units, 0 when not visible), `alive`, `teammate`, `spoke`, `dist` |
| `p.meeting` | `None` when the `meeting` observation is empty, else a `MeetingView`: `active`, `state` (`"discussion"`, `"voting"`, `"results"` or `"none"`), `anonymous`, `revealed`, `last` (the result is from a previous meeting), `tie`, `dead`, `voted`, `reporter`, `votes`, `skips`, `ejected`, `impostor_known`, `ejected_impostor`, `who_voted` (voter x target matrix, last column = skip; zeros with anonymous votes) |
| `p.sabotage` | `active`, `kind` (`"lights"`, `"comms"`, `"reactor"`, `"oxygen"`...), `countdown`, `cooldown`, `doors_closed` |
| `p.tasks`, `p.pending_tasks` | the player's task list: `TaskView` with `done`, `progress`, `type`, `room` |
| `p.cooldowns` | `kill`, `ability`, `ability2`, `sabotage`, normalised to 0-1 |
| `p.chat` | the new chat messages (`from`, `text`) |
| `p.can(button)` | the HUD button is valid now (`"use"`, `"report"`, `"kill"`, `"vent"`, `"sabotage"`, `"ability"`, `"ability2"`, `"pet"`, `"map"`, `"admin"`, `"close"`) |
| `p.can_target(k)`, `p.can_chat`, `p.can_sabotage(name)` | player `k` is a valid vote or ability target (`None` = skip); chat is open; this sabotage is valid |
| `p.name_of(k)`, `p.mentioned(text)` | player `k`'s display name; the players a chat message names (by display name or `player_N`) |
| `p.obs`, `p.info`, `p.step`, `p.index` | the raw observation and info, the bot's step counter, its player number |

### `Act`

Every part is independent, as in the action space; the methods chain: `Act(self.spec).move(3).press("use").say("hi")`.

| Method | What it sets |
|---|---|
| `move(direction)` | movement 0-8 (0 = stand still, 1 = up, then clockwise) |
| `move_towards(dx, dy)` | the movement closest to that direction |
| `press(*buttons)` | HUD buttons, by name |
| `click(x, y)` | a mouse click at screen position `(x, y)` in [0, 1] |
| `say(text)` | a chat message (up to 100 characters) |
| `vote(player)` | assisted: vote or ability target `player` (an index), `None` to skip |
| `sabotage(name)` | assisted: a sabotage by name (`"lights"`, `"comms"`, `"reactor"`, `"oxygen"`, `"door_0"`...) |
| `vent_to(direction)` | assisted: `"left"`, `"center"` or `"right"` |
| `images(*ids)` | assisted, Spirit Guide: up to 3 images (0-55) |
| `build()` | the action `Dict` (`on_step` may return the `Act` itself) |

The full meaning of each part is in [Actions](../environment/actions.md).

## Leagues

| League | What the bot may use | Use it as |
|---|---|---|
| `observation` | only what the agent observes, plus the map's floor plan and console positions (what any player knows) | a fair opponent or teammate |
| `privileged` | information the agent does not have (`TaskBot` reads the task list with the console positions) | a teacher or a reference |

`evaluate` marks its result `privileged` when any bot in the match is privileged.

## Registry

| Function | What it does |
|---|---|
| `register_bot(name, factory, league="observation", description="")` | registers a bot class (or factory) by name; `league` must be `"observation"` or `"privileged"` |
| `make_bot(spec, layout, seed=None, index=0, **kw)` | builds a bot from `"name"` or `"name:level"` (for example `"player:hard"`). A level only applies to `player` (without one it plays `normal`) and to bots built on `BotAI` (`medium`); a simple bot given a level raises `TypeError`. Unknown names raise `KeyError`; `**kw` goes to the bot's constructor |
| `BOT_REGISTRY` | the registered bots: `random`, `rule`, `player`, `task`, `smart`, and yours |

Pass `index`: it is the bot's own player number (`player_<index>`), which `PlayerBot` and `BotAI` need to read the other players' slots.

## PlayerBot

`PlayerBot` plays a normal match in either role. It uses only what the agent observes, plus the map's floor plan, which any player knows; it needs
`bind(geometry=..., map_size=...)` to walk anywhere.

```python
bot = make_bot("player:hard", env.layout, seed=0, index=3)
bot.bind(geometry=geometry, map_size=env.map_size)
...
print(bot.status())      # what it is doing now, such as "task", "repair" or "escape"
print(bot.explain(5))    # its last 5 changes of goal, with the score of every goal at that moment
```

| Constructor argument | Default | What it does |
|---|---|---|
| `skill` | `"normal"` | the level: `"easy"`, `"normal"`, `"hard"`, or your own `Level` (`dataclasses.replace(LEVELS["hard"], reaction=2)`, from `amongus_rl.playerbot`) |
| `kills`, `sabotages` | `True` | `False` makes a peaceful impostor, which only pretends to do tasks |
| `engineers` | `False` | tell it when the room has the Engineer role (a room option every player sees): a player using a vent is then a hint, not proof |

### How it decides

Every few steps (the level's reaction time) it gives each of its goals a score and follows the highest; the current goal gets a small bonus, so that it does not
hesitate between two. A goal acts at every step until another one wins.

| Crewmate goal | Score | When |
|---|---|---|
| report | 110 (90 if it is farther away) | it sees a body |
| flee | 100 | someone it saw kill is near |
| repair | 85 or less | a sabotage is on. The reactor and the oxygen are repaired by the nearest ones, one per console; lights and communications by whoever is close, unless someone is already on it |
| button | 70 | it knows who an impostor is and there is no body to report |
| company | 45 | it is alone with someone suspicious |
| task | 30 | it has tasks: it does them in the order with the shortest walk |
| wander | 5 | its tasks are done: it stays where the others are, because alone it is easy prey |

| Impostor goal | Score | When |
|---|---|---|
| self-report | 110 | it has a reason: someone is about to find the body, or (`hard`) there is someone to blame for it. At most once per match |
| escape | 100 | it is near a body, its own or somebody else's: it leaves by a vent (if the level uses them and nobody is looking) or on foot, to a fake task far away |
| kill | 95 | a crewmate is in reach and the level accepts the witnesses around |
| hunt | 50 | the kill is almost ready: it goes after whoever is most likely to be alone (`easy`: after the nearest player) |
| fake task | 30 | the rest of the time: it stands at the consoles of its fake task list for as long as each task takes |

Its sabotages always have a reason: `hunt` (lights out before a kill), `lure` (the reactor or the oxygen, whichever is farther from the body, after one), `slow` (keep the
crew away from its tasks) and `isolate` (shut the doors on a victim).

### What it remembers and how it votes

It remembers whom it saw, where, when and with whom, and turns that into evidence. Each piece counts once, however long it stays in sight.

| Evidence | Weight |
|---|---|
| it saw the player kill, or use a vent (3 with `engineers=True`) | 10 |
| the player was next to the body when it noticed it | 3 |
| the player says it was in a room it cannot have been in | 3 |
| someone says it saw the player kill or use a vent | 3 |
| the player was the last one seen with the victim, with at most one other | 2 |
| someone finds the player suspicious | 0.5 |

Reporting a body is never evidence. In a meeting a crewmate says only what is true: whom it saw doing what, and where it was. An impostor gives an alibi in a room without a
body and may blame someone. The lines have a fixed form, so that the bots understand each other; any other message that accuses someone still counts as an opinion.

### Levels

A level never gives the bot more information. One step is 1/6 s of game time.

| | `easy` | `normal` | `hard` |
|---|---|---|---|
| looks at its goals again every | 6 steps | 3 steps | step |
| remembers what it saw for | 20 s | 60 s | the whole match |
| with its tasks done | walks around alone | stays with the others | stays with the others |
| votes for | whoever the chat accuses most | whoever it has evidence against (from 3 points) | the same, and it checks alibis and clears whoever it had in sight |
| hunts | the nearest player | whoever is alone | whoever is alone |
| kills with someone else around | sometimes | only with a vent to leave by | never, unless it can report the body and blame that one person |
| leaves by a vent | no | yes | yes |
| sabotages to | hunt | hunt, lure, slow | hunt, lure, slow, isolate |
| reports its own kill | no | if someone is about to find it | also to blame someone |

Repairs, votes, sabotages and moving between vents use the assisted menu choices, so run it at the `assisted` level (see [Assistance](../environment/assistance.md)).

## SmartBot

`SmartBot` plays both roles using only what the agent observes:

- **Crewmate:** walks to the console of its nearest pending task (from its task list and the map's floor plan), presses `use` and stays until the task advances (giving
  up after 30 game seconds); reports bodies; repairs sabotages (see below). In a meeting it votes for its top suspect or skips.
- **Impostor:** roams, chases and kills when it pays off (`kill_patience`), sabotages lights, communications, reactor or oxygen now and then, never reports, and in a
  meeting accuses and votes for a crewmate, never a teammate.
- **Suspicion:** a player it saw within 3 units of a death it witnessed gets 3.0; whoever reported the body gets 0.3; each accusation in the chat adds the level's
  `gullible` weight. It votes on evidence only when the top suspect has at least 1.0.
- **Chat:** it speaks at most once per meeting. It says "saw X near the body" only about someone it really saw there; otherwise it repeats someone else's accusation as an
  opinion ("I think X is suspicious") or says a neutral phrase.
  With `chat="llm"` and `llm=LLMChat(...)`, a local language model writes the message instead, from what this bot observed: see
  [LLM chat](../environment/llm-chat.md#let-a-scripted-bot-talk).
- **Sabotage repairs:** after the level's reaction time, a living crewmate walks to the repair console and uses it. The reactor and oxygen have two consoles that must be
  covered together: each crewmate heads for the nearer one (its player number breaks ties) and switches to the other when it sees someone already at its own.

Votes and sabotages use the assisted menu choices (`target`, `sabotage`): at the `human` level their mask is empty and the bot does not vote or sabotage. It does not use
vents.

## Difficulty levels

These are the levels of `SmartBot` and of your own `BotAI` bots (`PlayerBot` has [its own three](#levels)): `beginner`, `easy`, `medium`, `hard`, `expert` (`amongus_rl.botapi.LEVELS`). One step is 1/6 s of game time.

| Level | `reaction` | `error_rate` | `evidence` | `talk` | `gullible` | `sabotage` | `kill_patience` | `repair_delay` |
|---|---|---|---|---|---|---|---|---|
| `beginner` | 8 | 0.35 | 0.10 | 0.05 | 0.9 | 0.001 | 0.0 | 60 (10 s) |
| `easy` | 4 | 0.20 | 0.35 | 0.15 | 0.7 | 0.003 | 0.2 | 36 (6 s) |
| `medium` | 2 | 0.08 | 0.65 | 0.30 | 0.4 | 0.006 | 0.5 | 18 (3 s) |
| `hard` | 1 | 0.02 | 0.90 | 0.45 | 0.2 | 0.010 | 0.8 | 8 (1.3 s) |
| `expert` | 1 | 0.00 | 1.00 | 0.60 | 0.1 | 0.015 | 1.0 | 3 (0.5 s) |

| Parameter | What it controls |
|---|---|
| `reaction` | the bot decides its movement every N steps and repeats it in between (buttons are pressed at every step) |
| `error_rate` | per step, the probability of swapping the movement for a random one |
| `evidence` | in a meeting, the probability of voting for the top suspect (otherwise it skips) |
| `talk` | per meeting step, the probability of saying something (once per meeting) |
| `gullible` | the suspicion each chat accusation adds |
| `sabotage` | impostor: per step, the probability of starting a sabotage when it can |
| `kill_patience` | impostor: with more than one crewmate in sight, it kills only with probability `1 - kill_patience` per step; alone with the victim it always kills |
| `repair_delay` | steps between a sabotage starting and a crewmate heading for the repair |
| `memory` | declared (30 to 3000 steps) but has no effect yet |

How each level plays:

- **`beginner`:** decides every ~1.3 s, a third of its moves are random; almost always skips the vote; believes any accusation; as impostor, kills in front of everyone.
- **`easy`:** decides every ~0.7 s, 1 move in 5 random; votes on evidence a third of the time; still gullible; a reckless impostor.
- **`medium`:** decides every ~0.3 s, few mistakes; votes on evidence two times out of three; kills with witnesses about half the time.
- **`hard`:** reacts at every step, 2% mistakes; votes on evidence 90% of the time; trusts what it saw over the chat; as impostor, waits to be alone with the victim and
  sabotages often.
- **`expert`:** no mistakes; always votes on the evidence it has; nearly ignores the chat; as impostor, kills only when the victim is the only one in sight.

A `Skill` is a frozen dataclass: build your own with `dataclasses.replace(LEVELS["hard"], error_rate=0.1)` and pass it as `skill=` to a `BotAI` bot.

## Comparing bots

`amongus_rl.evaluation.evaluate` plays N matches with fixed seeds, puts one bot spec in each role and returns the metric summary:

```python
from amongus_rl import amongus_v1
from amongus_rl.evaluation import evaluate

out = evaluate(lambda: amongus_v1.parallel_env(num_players=5, max_cycles=300), crew="smart:medium", impostor="smart:hard", episodes=20, seed=0)
print(out["league"], out["summary"]["by_role"])
```

| Argument | Default | What it does |
|---|---|---|
| `make_env` | required | a function that builds the environment (it is closed at the end) |
| `crew`, `impostor` | `"smart:medium"` | the bot spec for each role |
| `episodes` | 10 | matches to play; episode `k` uses seed `seed + k` |
| `seed` | 0 | the first seed |
| `geometry` | `None` | the map geometry, so the bots can walk on the real game (`MapGeometry.load("Skeld")`) |
| `overrides` | `None` | `{player_index: spec}`: the same bot for that player in every match, whatever its role (for example a registered bot that wraps your trained agent) |

It returns `records` (one full episode record per match), `summary` (see [Metrics and recording](metrics-and-recording.md)), `league` and `lineup`. On the fake mod the
same seed gives the same matches; the real game is not deterministic, so repeating a seed gives similar, not identical, matches: compare averages over many episodes.

`scripts/run_matches.py` does the same from the command line and prints the league, the winners and, per role, the win rate, mean return, task fraction and invalid
actions:

```bash
uv run python scripts/run_matches.py --crew smart:medium --impostor smart:hard --episodes 20                                    # the fake mod
uv run python scripts/run_matches.py --crew smart:easy --impostor smart:expert --episodes 10 --port 7777 --out measurements/evaluation/episodes.jsonl   # the real game
```

| Flag | Default | What it does |
|---|---|---|
| `--crew`, `--impostor` | `smart:medium` | bot specs |
| `--episodes` | 10 | matches |
| `--players`, `--impostors` | 7, 1 | players and impostors |
| `--steps` | 2000 | steps before truncation |
| `--seed` | 0 | first seed |
| `--port` | none | the mod's port; without it the fake mod is used. With it, the game must be open at the main menu and the map geometry extracted |
| `--map` | `Skeld` | the map (real game) |
| `--time-scale` | 5.0 | game speed (real game, `assisted` level) |
| `--out` | none | write every episode record to this JSON Lines file |

## A match of `TaskBot`s: `scripts/npc_match.py`

Plays one match on the real game with a `TaskBot` in every seat, from a fresh match: they walk the map, do their tasks and the impostor kills. Every 300 steps it prints
the phase, who is alive, each player's tasks and what each bot is doing (and flags bots that did not move); at the end, the winner and the reason.

```bash
uv run python scripts/npc_match.py --port 7777
uv run --extra viz python scripts/npc_match.py --port 7777 --render human --peaceful     # the monitor window; the impostor kills nobody
```

| Flag | Default | What it does |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, 7777 | the mod's address (the game open at the main menu) |
| `--map` | `Skeld` | the map (its geometry must be extracted) |
| `--players`, `--impostors` | 7, 1 | players and impostors |
| `--steps` | 4000 | steps before truncation (6 per second of game time) |
| `--time-scale` | 5.0 | game speed |
| `--render` | `none` | `human` opens the pygame monitor |
| `--assist` | `config/assist_tasks.yaml` | the task times file (`assisted` level) |
| `--seed` | 0 | seed |
| `--peaceful` | off | the impostor kills nobody, so the crew can win by tasks |
