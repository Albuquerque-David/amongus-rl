# The Skeld

The Skeld is the map the environment supports. This page lists what an agent finds on it: rooms, vents, doors, sabotages and tasks.

![The Skeld as the extraction script measures it: the walkable floor, the task consoles (dots), a path planned from the start in the Cafeteria to the Swipe Card console in Admin, and the 16 x 16-unit window of the map observation around the start, whose walkable layer is drawn on the right as 32 x 32 cells](../../../static/img/skeld-map-light.png#gh-light-mode-only)![The Skeld as the extraction script measures it: the walkable floor, the task consoles (dots), a path planned from the start in the Cafeteria to the Swipe Card console in Admin, and the 16 x 16-unit window of the map observation around the start, whose walkable layer is drawn on the right as 32 x 32 cells](../../../static/img/skeld-map-dark.png#gh-dark-mode-only)

## Using it

```python
from amongus_rl import amongus_v1

env = amongus_v1.parallel_env(num_players=7, mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld")
```

- `map_name="Skeld"` sets the room's map when the environment creates the match, and loads the map geometry for the `map`, `minimap` and `ship` observations.
- The geometry is generated from your own copy of the game with `scripts/extract_map_geometry.py` ([Map and navigation](../../environment/map-and-navigation.md#extracting-it)).
- The match starts in the Cafeteria, around the emergency button.

## Rooms

The names are the game's (`SystemTypes`), the same ones the `tasks` observation uses: `Admin`, `Cafeteria`, `Comms` (Communications), `Electrical`, `Hallway`
(the corridors), `LifeSupp` (O2), `LowerEngine`, `MedBay`, `Nav` (Navigation), `Reactor`, `Security`, `Shields`, `Storage`, `UpperEngine`, `Weapons`.

## Vents

Impostors and Engineers move between connected vents by clicking the game's arrows or, with assistance, with `vent_to` (`left`, `center`, `right`; the mask shows
which ones exist). Clicking the arrows has not been checked in the real game yet; see [Actions](../../environment/actions.md#vents).

Six separate networks:

- Reactor - Upper Engine;
- Reactor - Lower Engine (another vent in Reactor);
- Electrical, Security and MedBay, each connected to the other two;
- Cafeteria, Admin and the corridor between them, each connected to the other two;
- Navigation - Weapons;
- Navigation - Shields (another vent in Navigation).

## Doors

13 doors in 7 rooms. An impostor closes all the doors of a room at once from the sabotage map or, with assistance, with a `door_N` slot of the `sabotage` part
(the raw state's `sabotage_doors` gives each slot's room). See [Actions](../../environment/actions.md#sabotage).

| Room | Doors |
|---|---|
| Cafeteria | 3 |
| Storage | 3 |
| Upper Engine | 2 |
| Lower Engine | 2 |
| Electrical, MedBay, Security | 1 each |

## Sabotages

| Sabotage | `sabotage` choice (assistance) | Repair |
|---|---|---|
| Fix lights | `lights` | the switches in Electrical |
| Comms | `comms` | the console in Communications |
| Reactor meltdown | `reactor` | both hand scanners in Reactor, at the same time |
| Oxygen depleted | `oxygen` | the keypads in O2 and Admin |
| Doors | `door_N` | they open again by themselves |

How each repair is done with the mouse: [Tasks](../tasks.md#sabotage-repairs).

## Tasks

Every task of the Skeld, with its steps, rooms and how to do it with the mouse: [Tasks](../tasks.md).
