# Responsible use

What this project is for, what Innersloth's mod policy asks and how the project follows it, and what you may and may not do with it.

> *This mod is not affiliated with Among Us or Innersloth LLC, and the content contained therein is not endorsed or otherwise sponsored by Innersloth LLC. Portions of the materials contained herein are property of Innersloth LLC. © Innersloth LLC.*

## What the project is

- A non-commercial research tool: a reinforcement-learning environment on top of your own copy of Among Us. It has no ads and no monetisation.
- It does not distribute the game or its artwork. Everyone uses their own copy.
- The mod refuses to operate outside Local mode, Practice or a local or private server ([safety lock](security.md#where-the-mod-operates)), always shows its stamp, and uses the game only through the code paths a player uses.
- Lab shortcuts (for example forcing roles or teleporting a player) exist for tests only: optional and off by default. See [Rules and lab shortcuts](../environment/rules-and-lab-shortcuts.md).

## Innersloth's mod policy

Innersloth publishes the rules for Among Us mods in its [mod policy](https://www.innersloth.com/among-us-mod-policy/). Read the current text yourself: it can change, and it does not grant a licence. Among other things it asks mods to:

- carry the non-affiliation disclaimer on the mod's page;
- show a mod stamp during gameplay, which may not be disabled;
- not imply that Innersloth endorses them;
- not distribute the base game;
- not add ads or monetisation inside the game, and not be hacks;
- be registered when they change gameplay on the official servers.

How this project relates to each point:

| Policy point | In this project |
|---|---|
| Disclaimer | in the README and in the footer of every page of this site |
| Mod stamp | the mod shows the game's own mod stamp (`ModManager.Instance.ShowModStamp()`, upper right) during all of gameplay and locks itself if it cannot ([details](security.md#the-stamp)) |
| No endorsement | the disclaimer (and the optional text stamp) say "not affiliated with or endorsed by Innersloth" |
| Base game | not distributed; nothing of the game is in the repository |
| Ads and monetisation, hacks | none |
| Official servers | the mod never operates on them, so it is not registered there |

## What you may do

- Run it in Local mode, Practice, or on a local or private server you control, with your own copy of the game.
- Train and evaluate agents and bots against the dummy players on your machine.
- Publish your code, results and papers. Report the assistance level and any lab shortcut you used: `infos[agent]["assist"]` gives a signature of the assistance settings, and results with assistance are not comparable with the `human` level.

## What you must not do

- Use it, or anything derived from it, on the official servers or in matches with other people.
- Remove or hide the stamp or the disclaimer, or present the project as official.
- Redistribute the game or files generated from it: the interop assemblies in `BepInEx/interop/`, the map geometry in `measurements/maps/` (derived from Innersloth's artwork; it stays on your disk and out of git), or the game's assets.

## Recordings and screenshots

- The images in `assets/` and the videos in `docs/static/media/` include footage of the game, with the non-affiliation notice on every frame; they are shown for illustration only.
- Screens captured from the game can show in-game names. The environment renames every player by default (`player_names="generic"`); check images before you share them.

## Studies with people

The environment fills a match with dummy players on your machine; people do not join it. A study where people play with or against your agents involves human participants: get the approval of an ethics committee and the participants' consent first, and keep it on a private server.
