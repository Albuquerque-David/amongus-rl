# Roadmap and known limitations

What the current version does not do yet, and the limits you should know before relying on it. Each item was checked against the code. There are no dates or promises here.

## Maps

- **The Skeld only.** Doing tasks by mouse, the map geometry and walking to the task consoles are validated on the Skeld. For MiraHQ, Polus, Airship and Fungle:
  - `scripts/extract_map_geometry.py` accepts them, but their geometry is not validated;
  - their assisted durations in `config/assist_tasks.yaml` are provisional per-category values;
  - their sabotages and doors have not been exercised;
  - map-specific movement (Airship's ladders and moving platform, Fungle's zipline) is not covered;
  - `vent_to` offers at most `left`, `center` and `right`.
- **A match that is already running keeps its map.** `map_name` is set as the room's map only when the environment creates the match; changing it later needs a new room.

## Match setup

- With the real game, `num_impostors` and `tasks_per_crew` do not change the room: the impostor count and the tasks come from the room's options. The environment warns once when what you asked for differs from the room.
- The `seed` does not control the game's draws (roles, spawn positions), so real-game episodes are not reproducible. `parallel_seed_test` passes on the fake mod only.

## Observation

- **A shapeshifted player is reported under their real identity**, while the game draws them as the player they imitate.

## Players and roles

- **One screen per match.** Only the game client's own player (`player_0`) has a screen, so `pixels`, `ui` and the virtual mouse exist for it alone. The other agents are dummies: at the `human` level they cannot operate minigames, vote by choice, sabotage or pick a vent exit. Their tasks take a configured time at the console ([Assistance](../environment/assistance.md)) and they vote only if the mod's `AutoVote` lab aid is on (off by default), and then at random ([Mod configuration](../reference/mod-config.md)). Several game clients in one match are not supported, so human-like multi-agent training (a screen for each learner) is not possible yet.
- **No people in the match.** The other players are always dummies. A Spirit Guide message to a player on another game client is not delivered.
- **Dummies' role abilities**: the Detective's notebook and Interrogate are unavailable to dummies, because the game creates the notebook's clues only for the
  client's own player. A dummy Scientist's vitals and a dummy Judge's overrule work, with the parts of the role logic the game runs only on a client done by
  the mod on the dummy's role ([Rules and lab shortcuts](../environment/rules-and-lab-shortcuts.md#dummy-players)). Dummies' ability cooldowns start ready at the
  beginning of a match; the mod counts them from the room's options only after a use.
- **`target` with assistance** covers votes, the Shapeshifter's shift and the Judge's overrule; other roles pick targets the way the game does (nearest player, or by mouse).
- **The `pet` mask can offer a press the game refuses.** It follows the game's `CanPet`, but next to the Cafeteria table at the start of a match pressing `pet` does
  nothing (a few steps away it works). Dummies are never offered `pet`.
- **`admin`** (the HUD button) belongs to Hide & Seek, which is not supported. In a normal match the admin map opens with `use` at the table.
- **Quick chat** (the game's chat of ready-made phrases, used by some accounts instead of free text) has not been tested: the `chat` action types free
  text.

## Bots

- The bots vote and sabotage only through the assisted menu choices, never by mouse.
- `PlayerBot` does not use role abilities, cameras, vitals or the admin table, and it plans no path through closed doors.
- `PlayerBot` needs the map geometry to walk, so on the fake mod it only reports, talks and votes.
- **Removed in v0.2.0:** the earlier bots `TaskBot` (`task`) and `SmartBot` (`smart`), replaced by `PlayerBot`. In your code and commands, change `task` and
  `smart:<level>` to `player:<level>` (`easy`, `normal` or `hard`), and `TaskBot.kill_enabled = False` to `PlayerBot(kills=False, sabotages=False)`.

## Multi-agent RL (experimental)

What works today:

- Every player can be an agent: `amongus_v1.parallel_env` is a PettingZoo `ParallelEnv` with an observation, an action mask and a reward per agent, and
  `env.state()` for centralised training (QMIX-style).
- The reference loop `run_parallel` drives every agent with one shared policy (parameter sharing); `examples/null_training.py --mode marl` runs it with a learner
  that learns nothing, on the fake mod or the real game. Scripted bots can fill any seat.
- `examples/ippo_marl.py` is a multi-agent PPO with one network per team (see [Multi-agent PPO](../training/ippo-marl.md)). It is tested to run, not to learn.
- All agents play at the `assisted` level (see [Assistance](../environment/assistance.md)): they walk, kill, vent, sabotage, report and use abilities through the
  game, and their tasks and votes go through the assistance.

What is missing:

- **No long multi-agent training has been run yet.** Only the single-agent PPO example has been trained for long; the multi-agent example has only been run for a
  few minutes, and MAPPO and QMIX have not been tried.
- **One game client per match** (see [Players and roles](#players-and-roles)): only `player_0` has a screen, the mouse and the minigames. For every agent to play
  like a human, each would need its own copy of the game joining the same room, kept in step with the others; this is not supported yet.

## Learning

- The PPO example learns its task without helpers, but slowly and not to the end: it does not yet finish all four tasks of the crewmate. See
  [PPO example](../training/ppo-example.md).
- There is no generic adapter that flattens the nested observation for libraries that only read vectors (the examples flatten it themselves: `examples/discrete_env.py` and the PPO example's `examples/crew_task_env.py`).

## Platform and distribution

- Linux with Steam and Proton is the only tested platform; Windows is not tested or supported.
- Several copies of the game work on Linux only, in lockstep. See [Several copies](../running/multiple-copies.md).
- The package is not on PyPI and the environment is not in Gymnasium's registry (`gymnasium.make` does not know it): install from a clone with uv.

## The mod

- **No automated tests in the game.** The CI runs on the fake mod and reads the mod's source; the safety lock and the mod's behaviour are checked in the game by hand.
