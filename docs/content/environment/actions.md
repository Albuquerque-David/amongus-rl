# Actions

This page covers what an agent can do at each step: the action dictionary, the action mask, and how roles, vents, sabotage, ghosts, meetings and chat fit into it.
Exact indices and value tables are in the [full reference](../reference/spaces.md) (section 3).

## The action dictionary

An action is a `Dict` with one entry per kind of input. The entries are independent: in one step you can walk, press several buttons, use the mouse and type.

| Part | Space | What it does | Levels |
|---|---|---|---|
| `move` | `Discrete(9)` | keyboard movement: stand still or walk in one of 8 directions | all |
| `buttons` | `MultiBinary(11)` | the HUD buttons, each one pressed or not | all |
| `mouse` | `Dict(event: Discrete(5), pos: Box(0, 1, (2,)))` | a mouse event at a point of the screen, see [Mouse](mouse.md) | all |
| `chat` | `Text(100)` | text typed and sent to the game chat; `""` sends nothing; a local LLM can write it, see [LLM chat](llm-chat.md) | all |
| `target` | `Discrete(num_players + 2)` | vote or ability target: `0` nothing, `k` = `player_{k-1}`, the last value = skip | `assisted`, `instant` |
| `sabotage` | `Discrete(24)` | a sabotage chosen directly | `assisted`, `instant` |
| `vent_to` | `Discrete(4)` | the neighbouring vent to move to: `none`, `left`, `center`, `right` | `assisted`, `instant` |
| `images` | `MultiDiscrete([57, 57, 57])` | a Spirit Guide message: up to 3 images (`0` = empty slot, `i` = image `i - 1` of the game's set of 56) | `assisted`, `instant` |

The last four parts are menu choices that a human player makes with the mouse. They let an agent skip the clicking when you turn on an
[assistance level](assistance.md); at the default `human` level their mask is all zero and the same effects are reached with the mouse.

## Building an action

```python
from amongus_rl import amongus_v1, protocol

env = amongus_v1.parallel_env(num_players=5)            # the fake mod; pass mod_address=("127.0.0.1", 7777) for the real game
obs, infos = env.reset(seed=0)

action = env.actions.noop()                              # does nothing, valid in any state
action["move"] = 3                                       # walk right...
action["buttons"][protocol.BUTTONS.index("use")] = 1     # ...and press `use` in the same step
print(env.actions.violations(action, obs["player_0"]["action_mask"]))   # parts the mask forbids now, [] if none

sampled = env.action_space("player_0").sample(mask=obs["player_0"]["action_mask"])   # a random valid action
obs, rewards, terminations, truncations, infos = env.step({"player_0": action})     # agents left out of the dict do nothing
```

`env.actions` is the `ActionSpec` for the environment's number of players: `noop()`, `space()`, `mask_space()`, `violations(action, mask)` and
`to_wire(action, agents)` (the message the mod receives). With the single-agent wrapper it is `env.env.actions`. `protocol.BUTTONS`, `protocol.MOUSE_EVENTS`,
`protocol.SABOTAGES` and `protocol.VENT_TO` give the names in index order.

## The action mask

`obs[agent]["action_mask"]` has the same parts, one 0/1 array each (1 = valid now):

| Mask key | Shape | What is valid |
|---|---|---|
| `move` | `(9,)` | always all 1; the game decides whether you actually move |
| `buttons` | `(11,)` | the buttons the game enables now (table below) |
| `mouse_event` | `(5,)` | `none` always; the other events only while an interface is open |
| `chat` | `(1,)` | the game accepts a chat message now |
| `target` | `(num_players + 2,)` | `0` always; with assistance, the valid targets and skip |
| `sabotage` | `(24,)` | `0` always; with assistance, the sabotages available now |
| `vent_to` | `(4,)` | `0` always; with assistance, the neighbours of the vent you are in |
| `images` | `(3, 57)` | column `0` always; with assistance, every image while the Spirit Guide can send |

- The mask is read from the game at every step. For the player with a screen it comes from the HUD buttons (shown, with a target, not cooling down); for
  dummy players it comes from the game's own rules (ranges, cooldowns, role).
- `space.sample(mask=...)` respects it; the action space converts the mask to the formats Gymnasium's subspaces expect.
- The mask is a guide, not a filter you must apply. The mod checks every button with the game right before applying it, and an invalid action does nothing.
- The "nothing" value of every part is always valid, so `env.actions.noop()` is always a valid action.
- The `chat` mask has one entry. Which characters can appear is limited by the `Text` space's character set (see the reference).

## Moving

`move` is `0` (still) or `1` to `8`, clockwise from up: `1` up (+y), `2` up-right, `3` right (+x), `4` down-right, `5` down, `6` down-left, `7` left, `8` up-left.
Diagonals are normalised, so every direction walks at the game's speed. The game decides the rest: walls stop you, you cannot walk while a minigame is open,
during a meeting or inside a vent, and ghosts pass through walls. A movement lasts one step; in `realtime` mode a late movement goes on for about one second of
real time, see [Time](../running/time.md).

## HUD buttons

| Index | Button | What it does | Valid when |
|---|---|---|---|
| 0 | `use` | uses the nearest usable thing: a task console, a sabotage repair console, the emergency button, the admin table... | the game's use button has a target |
| 1 | `report` | reports the body in range | the report button is enabled |
| 2 | `kill` | kills the player in range | the kill button has a target and is not cooling down |
| 3 | `vent` | enters the vent in range, or leaves the one you are in | you are in a vent, or the vent button has a target |
| 4 | `sabotage` | opens the sabotage map | see [Sabotage](#sabotage) |
| 5 | `ability` | the role's ability button | the button is enabled and not cooling down, or an effect you can undo is running |
| 6 | `ability2` | the role's second button (Detective's Interrogate, Spirit Guide's send) | as `ability` |
| 7 | `pet` | pets your pet | the game shows the pet button (you wear a pet; see [Pets](#pets)) |
| 8 | `map` | opens or closes the map; while it is open the `minimap` observation is filled | the map button is shown |
| 9 | `admin` | the HUD admin map of Hide and Seek | never: Hide and Seek is not supported |
| 10 | `close` | closes the top window: the minigame, else the map, else the chat (Esc) | a minigame, the map or the chat is open |

- Buttons pressed in the same step are applied in this order: `close`, `map`, `sabotage`, `use`, `report`, `kill`, `vent`, `ability`, `ability2`, `pet`, `admin`.
  The mouse is applied after the buttons, then the chat.
- During a cooldown the HUD shows the remaining time of a running effect (shapeshifted, invisible, tracking, in a vent, a panel open). In that case `ability` stays
  valid, because pressing it again undoes the effect.
- In a normal match the admin map opens with `use` at the admin table.
- The game's own cooldowns apply: in the observation, `obs` carries the remaining fraction of the kill, ability, ability 2 and sabotage cooldowns.

## Roles and abilities

The game draws the roles from the room's options; `role_type` in the observation tells the agent its exact role. Every impostor role (`Impostor`,
`Shapeshifter`, `Phantom`, `Viper`) can `kill`, `vent` and `sabotage`; every living player can `use` and `report`, and the local player can open the `map`.
The table lists what each role adds.

| Role (`role_type`) | Team | Own buttons | Notes |
|---|---|---|---|
| `Crewmate` | crew | none | |
| `Scientist` | crew | `ability` opens the vitals panel | `close` closes it; the battery runs down while it is open and recharges as you complete tasks. The optional `vitals` observation gives what it shows ([Observation](observation.md#optional-keys-extra_obs)) |
| `Engineer` | crew | `ability` enters and leaves vents | dummy Engineers use `vent` |
| `Noisemaker` | crew | none | passive role: its alert goes off when it is killed (reward `noisemaker_alert`) |
| `Tracker` | crew | `ability` tracks the nearest valid player | no menu |
| `Detective` | crew | `ability` opens the notebook; `ability2` interrogates | Interrogate needs a victim page in the notebook (a body reported in a meeting), a living player within the ability's distance and its cooldown over |
| `Judge` | crew | overrules a vote during a meeting | see [Meetings and voting](#meetings-and-voting) |
| `Impostor` | impostor | none | |
| `Shapeshifter` | impostor | `ability` opens the portrait menu; press it again to shift back | pick the portrait with the mouse, or `ability` + `target` with assistance |
| `Phantom` | impostor | `ability` vanishes and reappears | |
| `Viper` | impostor | none | its victims' bodies dissolve after the room's `ViperDissolveTime` and can no longer be reported (reward `viper_ability`) |
| `CrewmateGhost` | crew | none | ghost: keeps doing tasks |
| `GuardianAngel` | crew | `ability` protects the nearest living player | ghost |
| `SpiritGuide` | crew | `ability` opens the image panel, `ability2` sends | ghost; the game shows it as "Influencer". With assistance, the `images` part sends directly |
| `ImpostorGhost` | impostor | none | ghost; see [Ghosts](#ghosts) |

Every role was exercised in the real game with the HUD buttons and the mouse. To force a role in a test, use the `set_roles` lab shortcut
([Rules and lab shortcuts](rules-and-lab-shortcuts.md)).

## Vents

- Whoever the game lets vent (the impostor roles and the Engineer) enters the vent in range with `vent` (the Engineer with `ability`). Inside a vent, `vent`
  leaves it.
- Moving to a neighbouring vent is a menu choice: with assistance, `vent_to` picks `left`, `center` or `right`, the game's arrows, and the mask lists only the
  neighbours that exist.
- Inside a vent the mouse is valid, and `ui` lists the arrows as `vent_arrow` elements, so at the `human` level you move between vents by clicking them. The click
  goes through the same controller path as a minigame's big buttons; it has not been checked in the real game yet.
- Right after leaving a vent the game ignores `sabotage` for a moment (an animation), even if the mask allows it; the press does nothing.

## Sabotage

The `sabotage` button is valid for a living impostor when the game would accept it: the button is not cooling down, no sabotage is in progress, the sabotage
system's own cooldown (separate from the button's) is over, and no closed doors are blocking sabotage.

- At the `human` level, `sabotage` opens the sabotage map and you click a system icon or a door with the mouse. The `map` button opens it too, even in the cooldown. The map's icons are not listed in the `ui`
  observation; find them in `pixels` or learn their positions.
- With assistance, the `sabotage` part chooses directly: `1` lights, `2` comms, `3` reactor, `4` oxygen, `8` to `23` the door slots `door_0` to `door_15`.
  Values `5` to `7` (`heli`, `seismic`, `mushroom`) belong to other maps. The mod opens the sabotage map and triggers the icon as a player would; a door slot
  closes the doors of one room, and the raw state's `sabotage_doors` says which room each slot is. The mask offers only what the game would accept now.
- Doors follow their own rule, the game's. The doors of a room can be shut when no sabotage is in progress and that room has waited 30 seconds since they last shut (every
  room waits 10 seconds at the start of a match). Doors shut elsewhere do not matter, and neither does the cooldown of the other sabotages, so the mask may offer doors alone.
- While any door is shut, the other sabotages are blocked.
- On the Skeld, lights, communications, reactor, oxygen and doors were checked in the real game.
- Dummy impostors sabotage only through the `sabotage` part (with assistance): a dummy has no screen, so its `sabotage` button opens nothing.
- Repairs are tasks for the crew: `use` at the repair console, then the repair minigame. The reactor needs two players at its two consoles at once, oxygen
  needs both of its consoles, and doors reopen by themselves. Consoles: [Skeld tasks](../reference/tasks.md).

## Ghosts

- A player who dies stays an agent until the episode ends and keeps acting as a ghost. The game assigns the ghost role (`CrewmateGhost`, `GuardianAngel` or
  `SpiritGuide` for the crew, `ImpostorGhost` for impostors).
- Ghosts walk through walls, see the whole map (see [Observation](observation.md)), chat with other ghosts and use their role's ability.
- Crew ghosts keep doing their tasks, and those tasks count for the crew's win by tasks.
- A ghost never gets `kill`, `report` or a vote. The Impostor Ghost's sabotage button shows, but the game does not open the sabotage map for a dead player, so the
  mask never offers `sabotage` to ghosts.
- Ghosts receive the team reward like the living: [Rewards and episodes](rewards-and-episodes.md).

## Meetings and voting

A meeting starts when someone presses `report` near a body, or uses the emergency button: `use` at the button opens the emergency window, and then you click its
big button (with assistance, the mod presses it after `emergency_seconds`). The game's limits apply: the button is blocked at the start of a match, during a sabotage and
for a while after a meeting, and the room sets how many meetings each player may call. A dummy has no window to open: it stands at the button for `emergency_seconds` and
then calls the meeting, if the game has the button active for it at that moment; otherwise nothing happens and it is free again.

During a meeting nobody walks, kills or reports. Voting depends on the level:

| | `human` | `assisted` / `instant` |
|---|---|---|
| vote for a player | click the portrait, then its confirm button ([Mouse](mouse.md)) | `target` = `k` for `player_{k-1}` |
| skip | click the skip button, then confirm | `target` = `num_players + 1` |
| after the result | click "Proceed" | automatic |
| Judge's overrule | choose the portrait, then click the overrule button that the game shows next to it | press `ability` with `target` in the same step (dummy Judges too) |

- The `target` mask offers the living players and skip while voting is open. Dead players do not vote.
- The Judge can overrule only when the game allows it: tasks done as the room requires, a use left, no overrule yet in this meeting, voting open and
  communications not sabotaged. The game decides the outcome: in the real game, overruling onto an impostor ejected that impostor, and overruling onto a
  crewmate ejected the Judge.
- The `chat` part works during meetings.
- Dummy players have no screen. At the `human` level they cannot vote by themselves, so they abstain unless you turn on the mod's `AutoVote` aid (off by
  default), which casts a random vote for them; see [Rules and lab shortcuts](rules-and-lab-shortcuts.md#meeting-and-minigame-aids).
- What the meeting shows (who voted, the votes, who was ejected) is in the `meeting` observation: [Observation](observation.md).

## Pets

A pet is a cosmetic that follows its player. The game shows the `pet` button only when you wear one (it shares its place on the HUD with the `use` button);
pressing it makes your character pet it.

- The environment does not change what anyone wears unless you ask: `pets="<pet id>"` equips that pet on every player at each `reset()`, and
  `pets={"player_0": "<pet id>"}` on some of them. It goes through the game's own RPC (`RpcSetPet`) and lasts for the match; your account's saved cosmetics do
  not change.
- Only a pet the game lists as unlocked for your account is accepted: the free ones (the empty pet, `pet_EmptyPet`, is "no pet") and those the account owns.
  `env.available_pets()` lists them. The mod never equips a pet the account does not have, and a refused id raises `ValueError`.
- The optional `pet` observation tells whether you wear a pet and are petting it now ([Observation](observation.md#optional-keys-extra_obs)).
- Checked in the real game: with no pet the game shows no pet button and the mask never offers `pet`. With a pet on, pressing `pet` while standing still makes
  the character pet it (`petting` turns on), and walking stops it. Dummies are never offered `pet`.
- The game can still refuse a press the mask offers: at the start of a match, next to the Cafeteria table, pressing `pet` did nothing, and a few steps away in open
  space it worked. The mask follows the game's own `CanPet`, which does not cover this case.
- Petting was tested with a temporary local build that allowed any pet, because the test account owns none. The published mod only equips pets the account may wear.

## Chat

- `chat` is the text of one message: up to 100 characters of the action space's character set (letters, digits, space, common punctuation and accented letters).
  `""` sends nothing.
- It is valid while the game shows the chat button: in the lobby, during meetings, and for ghosts. The game applies its own sending rules.
- The local player types into the game's own chat field; dummy players send through the game's chat command. The text is trimmed and cut to 100 characters.
- New messages reach every agent that can read them in `infos[agent]["chat"]` as `{from, text, tick, dead}`; a message written by a ghost (`dead`) reaches only
  ghosts, as in the game. The observation only says who spoke recently.
- To have a language model write the messages of an agent or a bot, see [LLM chat](llm-chat.md).

## The local player and dummy players

In a real-game match, `player_0` is the game's local player: it has the HUD, the screen and the virtual mouse. Every other player is a dummy that the mod adds
to the room. A dummy has no game client, so the mod does for it what a client would do, through the game's own code paths. The action space is the same for
every agent, but for a dummy:

- the mouse is never valid, and `ui` and `pixels` are zeros;
- only `use`, `report`, `kill`, `vent` and `ability` act (and `close`, for a Scientist's vitals); the other buttons do nothing;
- `use` at the console of a pending task, or at a repair console, keeps the dummy busy for a configured time and then completes the step
  ([Assistance](assistance.md#dummy-players));
- kills use the room's kill distance and need a clear line of sight; reports use the game's report distance;
- abilities: Phantom, Tracker and Guardian Angel act on `ability`; a Shapeshifter shifts with `ability` + `target` (assistance) and shifts back with `ability`;
- a Scientist opens its vitals with `ability` and closes them with `close` or `ability`. There is no screen: what the vitals show comes in the optional `vitals`
  observation. The battery and its recharge follow the game's rules, the vitals cannot open during a communications sabotage, and while they are open the dummy
  stands still and cannot start a task, like the local player inside a panel;
- a Judge overrules with `ability` + `target` during a meeting with assistance, under the same conditions as the local player;
- votes, sabotage choices, vent moves and Spirit Guide messages need an assistance level;
- the Detective's notebook and Interrogate are not available: the game creates the notebook's clues (the victim's page, where each suspect was) only for the
  client's own player, so a dummy Detective has none. `pet` is not available to dummies either.

The rules behind this, and the few values the mod keeps for dummies, are in [Rules and lab shortcuts](rules-and-lab-shortcuts.md).
