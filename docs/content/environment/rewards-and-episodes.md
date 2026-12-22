# Rewards and episodes

This page covers what each agent is paid, when an episode ends, what happens to players who die, and what `reset()` does in the game. The step-by-step lifecycle
of the API is in [Environment overview](overview.md).

## The default reward

- On the step the match ends with a winner, every agent of the winning team gets `+1` and every agent of the losing team gets `-1`.
- Every other step pays `0`, and so does a truncated episode.
- The team is the player's `role`: `crew` or `impostor`. Ghosts are paid like the living players of their team.
- The winner is the game's: the mod reads it when the game ends the match. The episode record keeps the game's reason as `end_reason` (such as
  `ImpostorsByKill`).

## Intermediate rewards

The terms below are **ready-made helpers** for rewards people often want (tasks, kills, votes, abilities...), each read from a signal the game reports and paid
following [the no-leak rule](#the-no-leak-rule). They are not the only rewards possible: anything else you write yourself, see [Your own reward](#your-own-reward).

They are off by default. You turn them on by name, with a weight (a negative weight is a penalty):

```python
from amongus_rl import amongus_v1

env = amongus_v1.parallel_env(num_players=7, intermediate_rewards={"task_done": 0.1, "kill": 0.1, "self_ejected": -0.5})
```

- An unknown name raises `ValueError`. Every reward the game's state can support faithfully is offered, including every role ability
  ([Role abilities](#role-abilities)); a name the environment ever had to refuse for that reason would say why in the message.
- A term pays its weight once per event (for `task_done`, `kill`, `own_kill`, `own_task_done` and `task_step`, once per task, death, kill or step).
- "Now" means the term is paid on the step it happens. "Deferred" means it is held and paid on the episode's last step; see
  [The no-leak rule](#the-no-leak-rule).
- Every term reads something the game reports; nothing is estimated. "Every crew agent" and "every impostor agent" include ghosts.
- Some terms read game facts the mod reports only for the rewards and the [debug mode](debug-mode.md): who killed whom (`kills`), kills a Guardian
  Angel's protection blocked (`failed_kills`), the body a meeting was called for (`meeting.body`), who started the sabotage (`sabotage_info.by`), the
  Guardian Angel protecting each player (`protected_by`), whether a Judge overruled a vote in the current meeting (`overruled`), who a Detective
  interrogated (`interrogations`), who sent a Spirit Guide message to whom (`spirit_messages`), a Viper's victims whose bodies dissolved before anyone
  reported them (`dissolves`), the Noisemaker's death alerts (`noisemaker_alerts`) and the room options (`room_options`). They are hidden information: no
  observation contains them. The mod records them with hooks on the game's own methods (the kill, the meeting call, the sabotage request, the
  interrogation, the message send, the Viper's body, the Noisemaker's alert) without changing what the game does.
- A term that reads one of these facts needs a mod that reports it. The mod announces them as features: `reward_facts` (`own_kill`, `sabotage_kill`,
  `guardian_save`, `body_reported`, `emergency_called`), `judge_overruled` (`judge_overrule`) and `role_facts` (`detective_interrogate`, `spirit_message`,
  `viper_ability`, `noisemaker_alert`). With an older mod the first `reset()` raises `RuntimeError`: rebuild and install the mod.

### Crew and tasks

| Term | Paid to | When | Game signal |
|---|---|---|---|
| `task_done` | every crew agent | its own tasks: now. Other players' tasks: now when the room's task bar updates always (`room_options.task_bar_mode` is `Normal`), deferred otherwise | the per-player `tasks_done` counters |
| `own_task_done` | the crew agent whose task was completed | now | its `tasks_done` counter |
| `task_step` | the crew agent whose task advanced | now | the `step` of each of its tasks in the mod's task report (a task with several steps pays each one). The report is read on every step, one more request to the mod |
| `sabotage_repaired` | every crew agent | now (everyone sees the alert end) | `sabotage_info.active` goes off during play (a sabotage that ends with a meeting or the match does not count) |

### Meetings

The vote terms are paid on the step the vote's result appears; `body_reported` and `emergency_called` on the step the meeting starts.

| Term | Paid to | When | Game signal |
|---|---|---|---|
| `vote_correct` | a crew agent that voted for an impostor | deferred (roles are hidden) | `meeting.results.voters` and the roles |
| `vote_wrong` | a crew agent that voted for a crewmate | deferred (roles are hidden) | `meeting.results.voters` and the roles |
| `vote_skip` | any agent that skipped | now (its own vote) | `meeting.results.voters` |
| `ejected_impostor` | every crew agent, when an impostor is ejected | now with the room's "Confirm Ejects" option, deferred otherwise | `meeting.results.exiled`; "Confirm Ejects" from `room_options.confirm_ejects` (the mod also sets `exiled_was_impostor` only then) |
| `ejected_crewmate` | every impostor agent, when a crewmate is ejected | now (impostors know their teammates) | `meeting.results.exiled` |
| `self_ejected` | the agent that was ejected | now | `meeting.results.exiled` |
| `undetected` | every living impostor that was not ejected | now | the meeting result and `alive` |
| `body_reported` | the agent that reported a body | now (its own action) | a meeting starts with `meeting.reporter` = the agent and `meeting.body` = the body's player |
| `emergency_called` | the agent that pressed the emergency button | now (its own action) | a meeting starts with `meeting.reporter` = the agent and `meeting.body` = -1 |

`vote_correct`, `vote_wrong` and `vote_skip` need who voted for whom, which the game only shows with the room's "Anonymous Votes" option off. With anonymous votes
they pay nothing.

### Impostors

| Term | Paid to | When | Game signal |
|---|---|---|---|
| `kill` | every impostor agent, x the number of deaths | now for an ejection or a death in its field of view (a ghost sees the whole ship); deferred otherwise | `alive` going false; the field of view is the observation's own (light radius and walls) |
| `own_kill` | the impostor agent that killed, x its kills | now (its own action) | a new entry of `kills` with the agent as `killer` |
| `sabotage_kill` | the impostor agent that killed while a sabotage was active | now (its own action) | a new entry of `kills`, with `sabotage_info.active` on at the start or the end of the step |
| `sabotage_started` | the agent that started the sabotage; every impostor agent when the game does not say who | now (its own action; everyone sees the alert) | `sabotage_info.active` comes on (lights, comms, reactor...; closed doors do not count) and `sabotage_info.by` |
| `vented` | the impostor that entered a vent | now | its `in_vent` |

`kill` counts every death, including an ejection and a teammate's; `own_kill` only the agent's own kills (an ejection is no one's kill). `undetected` is in
[Meetings](#meetings).

### Survival

| Term | Paid to | When | Game signal |
|---|---|---|---|
| `alive` | every living agent, on every step | now | `alive` |
| `death` | the agent that died, killed or ejected | now | `alive` going false |

### Role abilities

Counted when the state shows the ability took effect, not when the button was pressed.

| Term | Paid to | When | Game signal |
|---|---|---|---|
| `shapeshift` | a Shapeshifter that shapeshifted | now | its `shifted_as` is set |
| `vanish` | a Phantom that vanished | now | its `invisible` comes on |
| `tracker_track` | a Tracker that started tracking | now | its `tracking` comes on |
| `guardian_protect` | the Guardian Angel whose protection was applied | now | a player's `protected_by_guardian` comes on; `protected_by` names the Guardian Angel |
| `guardian_save` | the Guardian Angel whose protection blocked a kill | deferred (we could not confirm that the game shows the angel the blocked kill at once, so it waits for the episode's end) | a new entry of `failed_kills`, with `protected_by` |
| `engineer_vent` | an Engineer that entered a vent | now | its `in_vent` |
| `scientist_vitals` | a Scientist whose vitals panel opened | now | its `vitals` goes from closed (`null`) to open (a list, empty while communications are sabotaged) |
| `judge_overrule` | a Judge that overruled a vote in a meeting | now | its `overruled` comes on (the game's `JudgeRole.HasAlreadyOverruledThisMeeting`); needs a mod with the `judge_overruled` feature |
| `detective_interrogate` | a Detective that interrogated a suspect | now | a new entry of `interrogations` (the game's `DetectiveRole.Interrogate`); only the local player, since dummies cannot interrogate ([Actions](actions.md)) |
| `spirit_message` | a Spirit Guide that sent a message | now | a new entry of `spirit_messages`, from the game's panel or a dummy's send; receiving a message pays nothing |
| `viper_ability` | a Viper whose victim's body dissolved before anyone reported it | now (the Viper knows its kill and the room's dissolve time) | a new entry of `dissolves` (the game's `ViperDeadBody`: its collider turns off once dissolved); a body reported first pays nothing |
| `noisemaker_alert` | a Noisemaker whose death alert went off | now (its own death) | a new entry of `noisemaker_alerts` (the game's `NoisemakerRole.NotifyOfDeath`). The alert goes off when the Noisemaker is killed (by a Viper too), so it tells a kill apart from an ejection; `death` pays both |
| `ability_used` | any of the terms above other than `guardian_save` and `noisemaker_alert` | now | the sum of those ten signals; the Noisemaker's alert is left out because it goes off by dying |

### Chat (lab rewards)

These are easy to exploit: an agent learns to spam the chat or to name every player. Use them for experiments, not as the main signal.

| Term | Paid to | When | Game signal |
|---|---|---|---|
| `chat_sent` | an agent that sent a message during a meeting | now | a new message in `chat` from that agent, in the `meeting` phase |
| `accused_impostor` | a crew agent whose meeting message names a real impostor | deferred (roles are hidden) | the message contains the impostor's display name or `player_N` id as a whole word, in any case |

### Outcome breakdown

Paid with the outcome, on the step the match ends, to every agent of the winning team. The game's end reason (`end_reason`, such as `CrewmatesByTask` or
`ImpostorsByKill`) decides which one.

| Term | End reason contains |
|---|---|
| `win_by_tasks` | `ByTask` |
| `win_by_votes` | `ByVote` |
| `win_by_kills` | `ByKill` |
| `win_by_sabotage` | `BySabotage` |

A match that ends for another reason, such as a disconnection, pays none of them.

## The no-leak rule

A reward must never tell an agent something its player cannot know at that moment. Otherwise the reward becomes a hidden-information channel: a crewmate paid on
the step it votes for an impostor learns who the impostor is.

- A term is paid now when the player can know the event then: its own actions, its own death, what everyone sees (a sabotage alert, a meeting result), what its
  role is told (impostors know their teammates).
- Otherwise the term is deferred: held and paid on the episode's last step, whether it ends by termination or truncation. Once the episode is over the
  information can no longer be used.
- The room's options decide some cases. "Confirm Ejects" shows whether an ejected player was an impostor. "Taskbar Updates: Always" shows every task as it is
  completed. The mod reads both from the options the game uses in the match and reports them in `room_options` (`task_bar_mode`: `Normal` = always,
  `MeetingOnly`, `Invisible`; `confirm_ejects`). When the state does not report an option, the information counts as hidden. With `MeetingOnly` and
  `Invisible`, `task_done` still defers other players' tasks to the episode's last step.
- `kill` follows the same rule: an impostor that did not see its teammate's kill learns of it only later.

With `debug=True`, every step's `infos[agent]["debug"]` shows the split: `reward_terms` (paid now, plus what is released on the last step),
`reward_deferred` (held in this step), `reward_released` and `reward_pending`. The debug mode also checks that a hidden term is never paid early and that
everything held is paid once at the end; see [Debug mode](debug-mode.md).

## Your own reward

A reward the list does not have goes in your own code: wrap the environment and add to `rewards` after each `step()`. This one pays a small bonus the first time
each agent reaches a new part of the map:

```python
from amongus_rl import amongus_v1


class ExplorationBonus:
    """Adds `bonus` the first time each agent steps into a new cell of the map.

    It reads only the agent's own observation (its position), so it tells the agent nothing its player does not know: it respects the no-leak rule.
    """

    def __init__(self, env, bonus=0.01, cell=2.0):
        self.env, self.bonus, self.cell = env, bonus, cell

    def __getattr__(self, name):              # everything else (spaces, agents, close...) is the wrapped environment's
        return getattr(self.env, name)

    def reset(self, **kwargs):
        obs, infos = self.env.reset(**kwargs)
        self.seen = {a: set() for a in self.env.possible_agents}
        return obs, infos

    def step(self, actions):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        for a in rewards:
            me = self.env.layout.self_view(obs[a]["obs"])          # {"x": ..., "y": ..., "alive": ...}: positions divided by env.map_size
            cell = (int(me["x"] * self.env.map_size // self.cell), int(me["y"] * self.env.map_size // self.cell))
            if me["alive"] and cell not in self.seen[a]:
                self.seen[a].add(cell)
                rewards[a] += self.bonus
        return obs, rewards, terminations, truncations, infos


env = ExplorationBonus(amongus_v1.parallel_env(num_players=5, num_impostors=1, intermediate_rewards={"task_done": 0.1}))
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample(mask=obs[a]["action_mask"]) for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)   # rewards: the default, task_done and the bonus
env.close()
```

- Build it from what the agent itself knows: its observation (`obs`, decoded with `env.layout`, see [Observation](observation.md#decoding-the-vector)) and its
  `infos`. Then it follows the no-leak rule by construction.
- `env.state()`, `env.pending_tasks()` and the hidden facts are privileged information. A reward built from them can tell the agent something its player
  cannot know; hold such a reward and pay it on the episode's last step, as the environment does with its deferred terms.
- It mixes with the ready-made terms: both end up in the same `rewards[agent]`.
- The [PPO example](../training/ppo-example.md) shapes its reward this way, in its own environment wrapper (`examples/crew_task_env.py`), and lists what to
  watch for when you design one.

## When an episode ends

| Flag | Set for every agent when | Reward on that step |
|---|---|---|
| `terminations[agent]` | the match ends (the `phase` becomes `ended`) | the outcome, plus any intermediate terms and every deferred one |
| `truncations[agent]` | `max_cycles` steps have passed without an end | intermediate terms only, plus every deferred one |

- `max_cycles` (default `500`) counts environment steps since `reset()`. A step is 5 physics ticks by default, 1/6 s of game time, so 500 steps are about 83 s of
  game time; see [Time](../running/time.md).
- All agents end on the same step. After it `env.agents` is empty: call `reset()`.
- On that step every agent's `infos` has `episode` (the episode's statistics, in the Gymnasium and Stable-Baselines3 format), and on a termination also `winner`.
  See [Metrics and recording](../bots/metrics-and-recording.md).
- The match ends only by the game's rules, for example: the crew wins by finishing every task or ejecting every impostor; the impostors win by killing until they
  are as many as the crew, or when a reactor or oxygen sabotage is not repaired in time. The `DisableGameEnd` lab shortcut turns that check off, so episodes then end
  only by truncation ([Rules and lab shortcuts](rules-and-lab-shortcuts.md)).
- The single-agent wrapper returns the controlled player's reward, termination and truncation.

## Death and ghosts

No agent leaves the episode when its player dies. A dead player keeps receiving an observation, a mask and a reward, and keeps acting as a ghost until the
match ends, so the set of agents is fixed for the whole episode (convenient for centralised training such as QMIX). What ghosts can do: [Actions](actions.md#ghosts).

## Reset

`reset(seed=None, options=None)` returns `(observations, infos)`.

- On the fake mod, the same `seed` gives the same match. The real game draws roles, tasks and spawn points itself; the seed does not control them.
- With `auto_start=True` and the real game, `reset()` gets a new match running. From the main menu it creates a Local room, adds the dummy players and starts.
  After a match that ended it presses "Play Again" on the end screen (if that fails, it leaves and creates a room again). After a truncation, or a `reset()`
  in the middle of an episode, it leaves the room and creates a new one, so the new episode never inherits the previous roles and tasks.
- A reset in the real game takes a few seconds of room creation and loading. `skip_countdown=True` (a lab shortcut) and a smaller `start_settle` (the pause
  between the start's stages, default 3 s) shorten it; see [Time](../running/time.md).
- Without `auto_start`, a match with exactly `num_players` players must already be running, or `reset()` raises `RuntimeError`.
- Every reset sends the mod the assistance configuration, the player names, the `pets` you asked for and your `mod_config`.
- In strict mode the game stays frozen from `reset()` until the first `step()`.
- `infos[agent]` after a reset has `assist` (the [assistance](assistance.md) signature), `names` and, with `debug=True`, `debug`.
