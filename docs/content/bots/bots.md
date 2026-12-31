# Bots

Scripted bots play the players your agent does not control: as opponents, as teammates, as teachers or as baselines. This page covers the built-in bots, the bot API
for writing your own (`BotAI`, `Percept`, `Act`), the two leagues, [`PlayerBot`](#playerbot), the difficulty levels, the registry (`make_bot`, `register_bot`) and how to compare bots
(`evaluate`, `scripts/run_matches.py`, `scripts/npc_match.py`). To fill the other seats of a real match, use `PlayerBot`.

> **Note:** bots are for Local/Practice mode and local or private servers only. Never use them against the official servers. See
> [Responsible use](../project/responsible-use.md).

## Built-in bots

| Name | Class | League | What it does |
|---|---|---|---|
| `random` | `RandomBot` | observation | a valid random movement; each valid button with probability 0.3; a click at a random spot half the time an interface is open; rarely a chat phrase; random assisted choices |
| `rule` | `RuleBot` | observation | walks in one direction and turns now and then; presses `kill`, `report` and `use` whenever they are valid; closes any open interface; as impostor, chases the nearest visible crewmate |
| `player` | `PlayerBot` | observation | plays the normal game in both roles: does its tasks or pretends to, remembers what it saw, talks, votes on evidence, sabotages for a reason; three [levels](#levels) |

`random` and `rule` are for tests and for the fake mod: they know no map and have no levels. As an impostor `rule` never reports a body; `PlayerBot` may report its own
kill, when it has a reason to (see [How it decides](#how-it-decides)).

> **Note:** the built-in bots do not use the mouse on purpose (`random` only clicks at random spots). Run them at the `assisted` level (see [Assistance](../environment/assistance.md)): at the `human` level they cannot
> finish a task, vote or sabotage, because those need clicks.

## Using bots in a match

`make_bot` builds a registered bot; `bind` gives it the map geometry so it can walk to a place (see [Map and navigation](../environment/map-and-navigation.md)).
Every bot takes `act(obs, info)`: `info` carries the chat and the players' names, which `PlayerBot` and your own `BotAI` bots read (the simple bots ignore it).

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
- Replace any entry of `actions` with your agent's action to play it against the bots.
- `single_agent_env(bot=...)` sets up the other players itself, map included. `bot` is any registered spec, such as `player:hard` (default `rule`), and `bot_options` goes to
  each of them:

```python
env = amongus_v1.single_agent_env(agent="player_0", bot="player:normal", bot_options={"kills": False, "sabotages": False},   # peaceful players
                                  num_players=7, mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld",
                                  assist=AssistConfig.from_yaml("config/assist_tasks.yaml", "assisted"))
```

The fake mod is an open square with no map geometry, so there `PlayerBot` stands still: it only reports, talks and votes. Use `rule` for players that move.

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
| `privileged` | information the agent does not have, such as `env.state()` or `env.pending_tasks()` | a teacher or a reference |

Every built-in bot is `observation`; `privileged` is there for bots of your own. `evaluate` marks its result `privileged` when any bot in the match is.

## Registry

| Function | What it does |
|---|---|
| `register_bot(name, factory, league="observation", description="")` | registers a bot class (or factory) by name; `league` must be `"observation"` or `"privileged"` |
| `make_bot(spec, layout, seed=None, index=0, **kw)` | builds a bot from `"name"` or `"name:level"` (for example `"player:hard"`). A level only applies to `player` (without one it plays `normal`) and to bots built on `BotAI` (`medium`); a simple bot given a level raises `TypeError`. Unknown names raise `KeyError`; `**kw` goes to the bot's constructor |
| `BOT_REGISTRY` | the registered bots: `random`, `rule`, `player`, and yours |

Pass `index`: it is the bot's own player number (`player_<index>`), which `PlayerBot` and `BotAI` need to read the other players' slots.

## PlayerBot

`PlayerBot` plays a normal match in either role. It uses only what the agent observes, plus the map's floor plan, which any player knows. It is a set of rules, not a
trained model.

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
| `index` | 0 | its own player number |
| `kills`, `sabotages` | `True` | both `False` make a peaceful impostor, which only pretends to do tasks |
| `engineers` | `False` | tell it when the room has the Engineer role (a room option every player sees): a player using a vent is then a hint, not proof |
| `chat` | `"template"` | `"template"`: its own fixed lines. `"llm"`: a language model writes the message (see [LLM chat](../environment/llm-chat.md#let-a-scripted-bot-talk)) |
| `llm`, `llm_options` | `None` | with `chat="llm"`: the `LLMChat` client (required) and the options of its `LLMSpeaker` |

**What it needs:** the map geometry, through `bind`, to walk anywhere (without it, it only reports, talks and votes), and the `assisted` level, because its tasks,
repairs, votes, sabotages and moves between vents use the assistance (see [Assistance](../environment/assistance.md)).

### How it decides

Every few steps (the level's reaction time) it gives each of its goals a score and follows the highest; the current goal gets 5 points more, so that it does not
hesitate between two. A goal acts at every step until another one wins.

| Crewmate goal | Score | When |
|---|---|---|
| report | 110, or 90 | a body is in reach (110), or in sight and it walks there (90; it gives up for 15 s if it cannot get there in 15 s) |
| flee | 100 | someone it saw kill or use a vent is in sight, or was in the last 3 s |
| repair | 85 at most | a sabotage is on. Reactor and oxygen: 80, one player per console. Lights and communications: more the closer it is and the longer they last, and 0 for 12 s after it sees someone at the console |
| button | 70 | it saw who an impostor is, has not told a meeting yet and has no body to report: it calls an emergency meeting |
| company | 45 | it is alone with someone suspicious (3 points or more): it goes to where it last saw somebody else |
| task | 30 | it has tasks left: it does them in the order with the shortest walk |
| wander | 5 | its tasks are done: it stays where the others are, because alone it is easy prey, and after a minute in the same place it goes and looks in another room (`easy` walks around alone all the time) |

A dead crewmate goes on with its tasks, flying straight to them.

| Impostor goal | Score | When |
|---|---|---|
| self-report | 110 | it has just killed without witnesses and has a reason: someone arrives, or (`hard`) someone was near and can be blamed. At most once per match |
| escape | 100 | it is near a body, its own or somebody else's: it leaves by a vent (if the level uses them, one is near and no crewmate is in sight) or on foot, to a fake task far away. It runs from each body once, for 15 s at most |
| kill | 95 | a crewmate is in reach and the level accepts the people around. A kill that wins the match needs no privacy |
| hunt | 50 | at most a fifth of the kill cooldown is left: it goes after someone it saw in the last 20 s |
| fake task | 30 | the rest of the time: it stands at the consoles of its fake task list for about as long as a task takes, away from the bodies it knows of. `hard`, once it can kill, goes round the rooms where it has not been for longest instead, looking for someone |

On the side, an impostor sabotages, always for a reason:

| Reason | Sabotage | When |
|---|---|---|
| `hunt` | lights | it is about to kill |
| `lure` | the reactor or the oxygen, whichever is farther from the body | in the 10 s after its kill |
| `slow` | communications, the reactor or the oxygen, never the same twice in a row | the kill is still far off, to keep the crew from its tasks |
| `isolate` | the doors of the room | it can kill and is alone in the room with the victim |

### What it remembers

It remembers whom it saw, where, when and with whom, and turns that into evidence against each player. Each piece counts once, however long it stays in sight.

| Evidence | Points |
|---|---|
| it saw the player kill | 10 |
| it saw the player use a vent (3 with `engineers=True`) | 10 |
| the player was next to the body when it noticed it | 3 |
| the player says it was in a room it cannot have been in (only `hard` votes on it) | 3 |
| someone says it saw the player kill or use a vent (with `engineers=True`, a vent counts as an opinion) | 6 |
| the player was the last one seen with the victim, with at most one other | 2 |
| someone says it saw the player near the body, or last saw the victim with it | 1 |
| someone accuses the player of anything else | 0.5 |

Of what one speaker says against a player, only the heaviest thing counts.

Reporting a body is never evidence.

### What it says

It speaks for the first time 1 to 5 seconds after the meeting starts, plus its reaction time. The lines have a fixed form, so that the bots understand each other, and are
the same at every level, except for one lie of the `hard` impostor.

A **crewmate** says only what is true, in this order:

1. "I found a body in Electrical", if it reported one.
2. The strongest thing it knows about a living player: "I saw Ben kill Cleo in Electrical", "I saw Ben use a vent in MedBay", "I saw Ben near the body in Storage" or
   "I last saw Cleo with Ben in Admin".
3. Where it was: "I was in Weapons", or "I was in Weapons with Dan".

With nothing to say it asks "Where was the body?", or says "I saw nothing" if nobody died.

An **impostor** lies:

1. If it reported its own kill: "I found a body in Electrical. I saw Dan near the body in Electrical".
2. Otherwise it may accuse: "I think Dan is suspicious". It picks whoever was near its kill; else whoever is accused most in this meeting; else, half of the times,
   a random player who has given no alibi. It never accuses another impostor. When somebody has died, `hard` makes up a clue instead, which weighs more: "I last saw Cleo with Dan".
3. An alibi: a room it went through in the last minute, never the room of the body.

Whoever is accused answers once: a crewmate "I was in Weapons. It was not me", an impostor "It was not me. Dan is lying".

It also reads messages written in any other words, by your agent for example: a message that names a player next to a word such as "suspicious", "killed", "vented" or
"lying" is an accusation, unless it defends them ("not me", "innocent"). What a dead player writes is ignored.

### How it votes

It votes once: when it has read the chat for a while after the voting opened (2, 7.5 or 10 seconds, by level, and a little more for higher player numbers), or as soon as
everybody else has voted.

- **`easy`** votes for whoever was accused by most players in this meeting; one accusation is enough, and it breaks a tie at random. What it saw itself, a kill or a vent, counts
  too.
- **`normal`** adds up the points of the table above and votes for the player with most, from 3 points; below that, or with two players tied, it skips. Opinions alone hardly ever
  reach 3 points: it wants something it saw, a witness, or several players with a clue against the same one.
- **`hard`** does the same with two more checks and one exception. It compares what each player says about where it was with where it saw them, and it clears whoever it had in sight since the victims
  were last seen: against those, only a kill or a vent it saw counts. The exception: with three players left it always votes, for the most suspicious of the other two, because one
  more kill ends the match.
- **An impostor**, at any level, votes for the crewmate it accused itself. If it accused nobody it goes with the crowd: the crewmate accused by most other players, at random
  between equals; if there is none, it skips. It never votes for another impostor.

### Levels

A level never gives the bot more information. One step is 1/6 s of game time.

| | `easy` | `normal` | `hard` |
|---|---|---|---|
| looks at its goals again every | 6 steps | 3 steps | step |
| remembers what it saw for | 20 s | 60 s | the whole match |
| with its tasks done | walks around alone | stays with the others | stays with the others |
| votes for | whoever the chat accuses most | whoever it has 3 points against | the same, and it checks alibis and clears whoever it had in sight; with three players left, whoever is most suspicious |
| reads the chat before it votes for | 2 s | 7.5 s | 10 s |
| hunts | the nearest player | whoever is alone | whoever is alone |
| can kill and sees nobody | goes on with its fake tasks | goes on with its fake tasks | goes round the rooms |
| accuses someone, when another player reported the body, with | an opinion | an opinion | a made-up clue |
| kills in front of a crewmate | 7 times in 10, if there is only one | no | no |
| kills when a crewmate has just gone out of sight nearby | yes | only with a vent next to it | only if it can report the body and blame that one player |
| leaves by a vent | no | yes | yes |
| sabotages to | hunt | hunt, lure, slow | hunt, lure, slow, isolate |
| reports its own kill | no | if someone arrives | also to blame someone |

### Limits

- It does not use role abilities, cameras, vitals, the admin table or the mouse.
- Its paths do not go around closed doors.
- It understands accusations, alibis and sightings in the chat, not a conversation.
- A dead impostor does nothing useful: the game does not let it sabotage (see [Ghosts](../environment/actions.md#ghosts)).

## Difficulty levels

These are the levels of your own `BotAI` bots, in `amongus_rl.botapi.LEVELS`: `beginner`, `easy`, `medium` (the default), `hard` and `expert`. They are not `PlayerBot`'s, which has
[its own three](#levels). One step is 1/6 s of game time.

| Level | `reaction` | `error_rate` | `evidence` | `talk` | `gullible` | `sabotage` | `kill_patience` | `repair_delay` |
|---|---|---|---|---|---|---|---|---|
| `beginner` | 8 | 0.35 | 0.10 | 0.05 | 0.9 | 0.001 | 0.0 | 60 (10 s) |
| `easy` | 4 | 0.20 | 0.35 | 0.15 | 0.7 | 0.003 | 0.2 | 36 (6 s) |
| `medium` | 2 | 0.08 | 0.65 | 0.30 | 0.4 | 0.006 | 0.5 | 18 (3 s) |
| `hard` | 1 | 0.02 | 0.90 | 0.45 | 0.2 | 0.010 | 0.8 | 8 (1.3 s) |
| `expert` | 1 | 0.00 | 1.00 | 0.60 | 0.1 | 0.015 | 1.0 | 3 (0.5 s) |

`BotAI` applies these by itself:

| Parameter | What it controls |
|---|---|
| `reaction` | the bot decides its movement every N steps and repeats it in between (buttons are pressed at every step) |
| `error_rate` | per step, the probability of swapping the movement for a random one |
| `gullible` | the suspicion each chat accusation adds to `self.memory.suspicion` |

The others do nothing until your `on_step` reads them, from `self.skill`. What they are meant for:

| Parameter | Meaning |
|---|---|
| `evidence` | in a meeting, the probability of voting for the top suspect |
| `talk` | the probability of saying something in a meeting |
| `sabotage` | impostor: per step, the probability of starting a sabotage when it can |
| `kill_patience` | impostor: 1 = it kills only when alone with the victim; 0 = as soon as it can |
| `repair_delay` | steps between a sabotage starting and a crewmate heading for the repair |
| `memory` | steps to remember where it saw each player (30 to 3000) |

A `Skill` is a frozen dataclass: build your own with `dataclasses.replace(LEVELS["hard"], error_rate=0.1)` and pass it as `skill=` to a `BotAI` bot.

## Comparing bots

`amongus_rl.evaluation.evaluate` plays N matches with fixed seeds, puts one bot spec in each role and returns the metric summary:

```python
from amongus_rl import amongus_v1
from amongus_rl.evaluation import evaluate

out = evaluate(lambda: amongus_v1.parallel_env(num_players=5, max_cycles=300), crew="rule", impostor="rule", episodes=20, seed=0)
print(out["league"], out["summary"]["by_role"])
```

| Argument | Default | What it does |
|---|---|---|
| `make_env` | required | a function that builds the environment (it is closed at the end) |
| `crew`, `impostor` | `"player:normal"` | the bot spec for each role |
| `episodes` | 10 | matches to play; episode `k` uses seed `seed + k` |
| `seed` | 0 | the first seed |
| `geometry` | `None` | the map geometry, so `PlayerBot` can walk on the real game (`MapGeometry.load("Skeld")`) |
| `overrides` | `None` | `{player_index: spec}`: the same bot for that player in every match, whatever its role (for example a registered bot that wraps your trained agent) |

It returns `records` (one full episode record per match), `summary` (see [Metrics and recording](metrics-and-recording.md)), `league` and `lineup`. On the fake mod the
same seed gives the same matches; the real game is not deterministic, so repeating a seed gives similar, not identical, matches: compare averages over many episodes.

`scripts/run_matches.py` does the same from the command line and prints the league, the winners and, per role, the win rate, mean return, task fraction and invalid
actions:

```bash
uv run python scripts/run_matches.py --crew rule --impostor rule --episodes 20                                                       # the fake mod
uv run python scripts/run_matches.py --crew player:easy --impostor player:hard --episodes 10 --port 7777 --out measurements/evaluation/episodes.jsonl   # the real game
```

| Flag | Default | What it does |
|---|---|---|
| `--crew`, `--impostor` | `player:normal` with `--port`, otherwise `rule` | bot specs |
| `--episodes` | 10 | matches |
| `--players`, `--impostors` | 7, 1 | players and impostors |
| `--steps` | 2000 | steps before truncation |
| `--seed` | 0 | first seed |
| `--port` | none | the mod's port; without it the fake mod is used. With it, the game must be open at the main menu and the map geometry extracted |
| `--map` | `Skeld` | the map (real game) |
| `--time-scale` | 5.0 | game speed (real game, `assisted` level) |
| `--out` | none | write every episode record to this JSON Lines file |

## A bot match on the real game: `scripts/npc_match.py`

Plays one match on the real game with a `PlayerBot` in every seat, from a fresh match: a normal game, with tasks, kills, sabotages and meetings. Every 300 steps it prints
the phase, who is alive, each player's tasks, how far each one moved and what each bot is doing; at the end, the winner and the reason.

```bash
uv run python scripts/npc_match.py --port 7777
uv run --extra viz python scripts/npc_match.py --port 7777 --render human --peaceful     # the monitor window; the impostor only pretends to do tasks
```

| Flag | Default | What it does |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, 7777 | the mod's address (the game open at the main menu) |
| `--level` | `normal` | the bots' level: `easy`, `normal` or `hard` |
| `--map` | `Skeld` | the map (its geometry must be extracted) |
| `--players`, `--impostors` | 7, 1 | players and impostors |
| `--steps` | 4000 | steps before truncation (6 per second of game time) |
| `--time-scale` | 5.0 | game speed |
| `--render` | `none` | `human` opens the pygame monitor |
| `--assist` | `config/assist_tasks.yaml` | the task times file (`assisted` level) |
| `--seed` | 0 | seed |
| `--peaceful` | off | the impostor neither kills nor sabotages, so the crew can win by tasks |
