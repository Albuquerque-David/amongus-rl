# Skeld tasks

The Skeld is the only map supported. This page lists every task on it with its category, steps and rooms, how a player does it with the mouse, and how long it
takes at the `assisted` level. It also lists the sabotage repairs.

## How tasks work

- The game draws each crewmate's tasks. How many of each category a crewmate gets is a room option (`NumCommonTasks`, `NumShortTasks`, `NumLongTasks`;
  the `get_options` query reads them). Common tasks are the same for every crewmate in a match.
- Impostors get fake tasks that they cannot complete. The game's task list also holds text lines that are not tasks (a role's hint, with no steps); the
  environment leaves them out of the `tasks` observation.
- A task with several steps is done at several consoles, one step per console; the task list points to the next one. A single-session task has many steps done
  in one opening of the minigame.
- `tasks_done`, and the crew's win by tasks, count whole tasks. The `tasks` observation shows each task's progress ([Observation](../environment/observation.md)).
- Crew ghosts keep doing their tasks, and those count.
- Names are the game's: task types are its `TaskTypes`, rooms its `SystemTypes`, the same names the `tasks` observation uses. On the Skeld: `Admin`,
  `Cafeteria`, `Comms` (Communications), `Electrical`, `Hallway`, `LifeSupp` (O2), `LowerEngine`, `MedBay`, `Nav` (Navigation), `Reactor`, `Security`,
  `Shields`, `Storage`, `UpperEngine`, `Weapons`.

## Inventory

Category and steps are what the game reports (read from the real game). The assisted time is the game time per opening of the minigame, from
`config/assist_tasks.yaml`; an asterisk marks types with no Skeld entry in the file, which take their category's time.

| Type | Category | Steps | Rooms | Assisted time (s) |
|---|---|---|---|---|
| `AlignEngineOutput` | Long | 2 | `UpperEngine` and `LowerEngine` | 12 per engine |
| `CalibrateDistributor` | Short | 1 | `Electrical` | 6 * |
| `ChartCourse` | Short | 1 | `Nav` | 6 |
| `CleanO2Filter` | Short | 6, single session | `LifeSupp` | 6 for the session |
| `ClearAsteroids` | Long | 20, single session | `Weapons` | 12 for the session |
| `DivertPower` | Short | 2 | `Electrical`, then the room that receives the power (an engine, `Weapons`, `Shields`, `Nav`, `Comms`, `LifeSupp` or `Security`) | 6 per console |
| `EmptyChute` | Long | 2 | starts in `LifeSupp` | 12 per console * |
| `EmptyGarbage` | Long | 2 | starts in `Cafeteria` | 12 per console * |
| `FixWiring` | Common | 3 | three of `Admin`, `Cafeteria`, `Electrical`, `Nav`, `Security`, `Storage` | 8 per console * |
| `FuelEngines` | Long | 2 | `Storage`, then an engine, twice | 12 per opening |
| `InspectSample` | Long | 1 | `MedBay` | 12 |
| `PrimeShields` | Short | 1 | `Shields` | 6 |
| `StabilizeSteering` | Short | 1 | `Nav` | 6 |
| `StartReactor` | Long | 5, single session | `Reactor` | 12 for the session |
| `SubmitScan` | Long | 1 | `MedBay` | 12 |
| `SwipeCard` | Common | 1 | `Admin` | 8 |
| `UnlockManifolds` | Short | 1 | `Reactor` | 6 |
| `UploadData` | Short | 2 | a download console in another room (`Cafeteria`, `Comms`, `Weapons`...), then the upload in `Admin` | 6 per console |
| `VentCleaning` | Short | 1 | one vent, in any of many rooms | 6 |

At `instant` every time is 0. How times are resolved and how to change them: [Assistance](../environment/assistance.md#the-durations-file).

## Doing them with the mouse

At the `human` level the agent walks to the console, presses `use` and operates the minigame with [mouse events](../environment/mouse.md). Every type below was
completed in the real game with mouse actions only. Element names in backticks are the game's object names as listed in `infos[agent]["ui"]`; they can
change with the game's version.

| Type | Minigame (game class) | What to do |
|---|---|---|
| `AlignEngineOutput` | `AlignGame` | drag the slider (`engineAlign_slider`) to the centre line; once at each engine |
| `CalibrateDistributor` | `SweepMinigame` | three dials spin; click each dial's button (`calibratorButton`) when its pointer lines up with the target mark, one after the other |
| `ChartCourse` | `CourseMinigame` | drag the ship (`Ship`) along the course, through each of its points, to the destination |
| `CleanO2Filter` | `LeafMinigame` | drag each of the 6 leaves out through the exit the arrows point to, on the left |
| `ClearAsteroids` | `WeaponsMinigame` | click the asteroids as they cross the screen until 20 are destroyed |
| `DivertPower` | `DivertPowerMinigame`, then `AcceptDivertPowerGame` | in `Electrical`, drag up the slider of the target system; in the target room, flip the switch that accepts the power |
| `EmptyChute` | `EmptyGarbageMinigame` | press the lever (`garbage_leverHandle`), drag it down to the end and hold until the chute is empty; releasing early lets the lever spring back |
| `EmptyGarbage` | `EmptyGarbageMinigame` | as `EmptyChute` |
| `FixWiring` | `WireMinigame` | drag each of the 4 wires from the left to the node of the same colour on the right (`RightWireNode`) |
| `FuelEngines` | `MultistageMinigame` (refuel stage) | press and hold the button (`engineFuel_Button`) until the gauge is full: in `Storage` to fill the can, then at an engine to pour it |
| `InspectSample` | `SampleMinigame` | click the start button, wait while the samples are processed (about a minute), then click the sample the game marks as anomalous |
| `PrimeShields` | `ShieldMinigame` | click every unlit cell (`ShieldButton`, 7 of them) until all are lit |
| `StabilizeSteering` | `NavigationMinigame` | drag the crosshair to the centre and hold it there until the task completes |
| `StartReactor` | `SimonSaysGame` | a memory game in 5 rounds: the sequence lights up on the dark panel on the left; when the 3x3 keypad on the right lights up, click the same positions in the same order. Each round adds one item and a mistake loses the progress |
| `SubmitScan` | `MedScanMinigame` | nothing to click: the game walks the character onto the scanner and scans for about 10 s; keep the minigame open |
| `SwipeCard` | `CardSlideGame` | drag the card (`admin_Card`) into the reader, then swipe it across the reader in one motion at the speed the game accepts; too fast or too slow and the game rejects the swipe ("Too fast. Try again.", "Bad read") |
| `UnlockManifolds` | `UnlockManifoldsMinigame` | click the numbers 1 to 10 in order; each click plays a short animation during which clicks are ignored, and a wrong number starts over |
| `UploadData` | `UploadDataGame` | click the button (`dataTransfer_uploadButton`) and keep the minigame open until the transfer ends; once to download, once to upload |
| `VentCleaning` | `VentCleaningMinigame` | click the lid (`VentLidClosed`) to open the vent, then drag each piece of dirt (`VentDirt`) out |

- The minigame closes by itself when the step is done. Closing it earlier (`close`, or a click on its background or outside it) leaves the step undone.
- With `pixels` the agent sees what a human sees; `ui` gives the positions of the listed elements, not their colours or states (for example, which wire goes
  where, or which sample is anomalous).

## Sabotage repairs

While a sabotage is in progress, its repair shows as an extra line in the task list; it is not one of the player's tasks and is not counted in
`tasks_done`. A crewmate repairs it with `use` at the repair console, then the repair minigame (with the mouse at the `human` level; after the repair time with
assistance).

| Sabotage | Repair (task type) | Console(s) | Assisted time (s) |
|---|---|---|---|
| lights | `FixLights` | `Electrical` | 6 |
| comms | `FixComms` | `Comms` | 6 |
| reactor | `ResetReactor` | two in `Reactor`; two different players must hold them at the same time | 4 |
| oxygen | `RestoreOxy` | one in `LifeSupp` and one in `Admin`; both must be done | 6 |
| doors | none | the doors reopen by themselves | |

An unrepaired reactor or oxygen sabotage makes the impostors win when its countdown runs out (the `sabotage` observation carries the countdown). Living dummy crewmates
repair with the same times; dummy ghosts do not.
