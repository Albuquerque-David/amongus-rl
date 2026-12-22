# Mouse

This page explains the virtual mouse: how a `mouse` action becomes a click or a drag in the game, the `ui` observation that tells the agent where to click, and
how to do tasks, votes and the other interface actions with it.

## How it works

- The pointer is virtual and lives inside the game. The mod writes it into the game's own input layer (the touch controller the minigames read, and the click
  methods of the interface buttons), so the game treats it as a real mouse. Your desktop's mouse is never moved, and the game does not need focus or a visible
  window: the virtual mouse works in every [execution mode](../running/execution-modes.md), `headless` included.
- Only the local player (`player_0` in matches the environment creates) has a screen. For dummy players the mask allows only `none`.
- The first mouse event of a connection turns the virtual pointer on. From then until Python disconnects, the game ignores the real mouse.
- The mouse is valid only while an interface is open: a minigame (a task, the emergency button, an ability panel or menu), a meeting, the map or the chat.
  Otherwise the `mouse_event` mask allows only `none`.

## The mouse action

`action["mouse"] = {"event": int, "pos": np.array([x, y], dtype=np.float32)}`

| `event` | Name | Effect |
|---|---|---|
| 0 | `none` | nothing; the pointer stays where it is, pressed or not |
| 1 | `move` | the pointer glides in a straight line from where it is to `pos` during the step; if the button is down, this drags |
| 2 | `press` | the pointer jumps to `pos` and presses; it stays down until a `release` |
| 3 | `release` | the pointer jumps to `pos` and releases; releasing over the button that was pressed is a click, anywhere else cancels it |
| 4 | `click` | press and release at `pos` in the same step |

- `pos` is a point of the game screen, normalised to [0, 1]: `x` grows to the right, `y` grows downwards, `(0, 0)` is the top-left corner. Values outside are
  clipped.
- The pointer keeps its position and button state between steps, like a real mouse.
- A `move` is spread over the step's game time (5 physics ticks by default), so a minigame that measures speed sees a continuous motion.
- A `click` on a minigame area keeps the touch down for at least 3 frames and about 70 ms of real time; the step does not end before the click does.
- Holding the button on an interface button repeats like a held mouse button (for example, filling the fuel can).

### Where a click goes

A click reaches the game through one path only:

1. the interface button under the pointer (the one closest to the camera) gets it, but only the events that button handles (press, release, or both);
2. otherwise the minigame area under the pointer (a wire, a leaf, the card, the lever...) gets it as a touch;
3. the Spirit Guide panel's images get a click when the button is pressed and released over the same image.

- An open minigame is modal: the HUD behind it receives no clicks.
- As in the game, a click on the minigame's background or outside its window closes it, when nothing else is under the pointer. A policy that clicks at random
  closes minigames often, and closing an assisted task cancels it.

## The ui observation

`obs[agent]["ui"]` is a `(32, 5)` array with one row per clickable element of the open interface: `x` and `y` (the element's centre), `w`, `h` (normalised like
`pos`), and `kind / 9`. Unused rows are zero, and so is the whole array when nothing is open. Only the local player gets it.

`infos[agent]["ui"]` (local player only, on steps where something is listed) has the same elements with their names: `{name, kind, x, y, w, h}`.

| `kind` | Name | Element |
|---|---|---|
| 1 | `button` | an interface button of the open minigame or panel |
| 2 | `area` | another clickable or draggable part of the minigame (wire end, leaf, card, lever...) |
| 3 | `portrait` | a living player's portrait in a meeting, named `player_N` |
| 4 | `confirm` | the confirm button next to the chosen portrait, `confirm_N` |
| 5 | `skip` | the skip-vote button |
| 6 | `proceed` | "Proceed", after the vote result |
| 7 | `cancel` | the cancel button next to the chosen portrait, `cancel_N` |
| 8 | `meeting_ability` | the meeting's ability button |
| 9 | `overrule` | the Judge's overrule button next to the chosen portrait, `overrule_N` |

- Listed: the open minigame's active elements (except the background that closes it on an outside click), the Spirit Guide panel's images, and the meeting's
  elements that are on screen now. At most 32.
- Inside a vent, the arrows to the neighbouring vents are listed as `vent_arrow` (kind 1), and the mouse is valid there.
- Not listed: the map (including the sabotage map's icons), the chat window and the HUD buttons (those are the `buttons` part). For these, use
  the `pixels` observation.
- Names such as `admin_Card` are the game's object names. They may change with game versions.
- The fake mod has no interface list (`ui` is always zero there); its toy mouse only picks a sabotage on its toy sabotage map, and a click closes its toy map.

## Doing things with the mouse

A helper used in the examples below:

```python
import numpy as np
from amongus_rl import protocol

def mouse(env, event, x, y):
    """An action that only does this mouse event."""
    action = env.actions.noop()
    action["mouse"] = {"event": protocol.MOUSE_EVENTS.index(event), "pos": np.array([x, y], dtype=np.float32)}
    return action
```

### A task

1. Walk to the console of a pending task (the `map` observation marks them; see [Map and navigation](map-and-navigation.md)).
2. Press `use`: the minigame opens and the player cannot walk while it is open.
3. Operate it with mouse events, reading the positions from `ui`.
4. When the step is done the minigame closes by itself. A task with several steps continues at another console.

How each Skeld task is done: [Skeld tasks](../reference/tasks.md). A drag, here moving the card of Swipe Card into the reader:

```python
card = next(e for e in infos["player_0"]["ui"] if e["name"] == "admin_Card")
x, y = card["x"], card["y"]
script = [mouse(env, "press", x, y)]
script += [mouse(env, "move", x + 0.34 * k / 3, y) for k in (1, 2, 3)]   # three steps to the right
script += [mouse(env, "release", x + 0.34, y)]
for action in script:
    obs, rewards, terminations, truncations, infos = env.step({"player_0": action})
```

### An emergency meeting

`use` at the emergency button opens its window; click its big button. At the start of a match the game blocks the button for a while and the click does
nothing until then.

### Voting

1. When voting opens, click a living player's portrait (`player_N`, kind 3).
2. A confirm (`confirm_N`, kind 4) and a cancel (`cancel_N`, kind 7) button appear next to it; click confirm.
3. To skip, click `skip` (kind 5) and confirm it. The skip's confirm button is not in `ui`.
4. After the result, click `proceed` (kind 6). At the `human` level this click is yours.

The Judge, after choosing a portrait, clicks `overrule_N` (kind 9) when the game shows it.

### Abilities with a menu or panel

| Role | How |
|---|---|
| `Shapeshifter` | `ability` opens the portrait menu; click a portrait |
| `SpiritGuide` | `ability` opens a panel with 6 images around the ghost; click up to 3 images, then `ability2` sends the message; `ability` with the panel open cancels |
| `Scientist` | `ability` opens the vitals panel; `close` closes it |
| `Detective` | `ability` opens the notebook; `ability2` interrogates |

### Sabotage and the map

- `sabotage` opens the sabotage map; click a system's icon or a door. The icons are not in `ui`.
- `map` opens the map, `close` (or `map` again) closes it.

## Mouse or assistance

Every interface action above can also be done without the mouse at the `assisted` and `instant` levels: tasks finish after a set time, votes and other menu
choices become action parts. See [Assistance](assistance.md). The `human` level, the default, is the only one whose results compare with a human player.
