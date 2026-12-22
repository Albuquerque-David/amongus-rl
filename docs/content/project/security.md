# Security and trust

Using the real game means installing a mod into it. This page says what you install, what the mod can and cannot do, what it writes, and how to check it yourself in `mod/AmongUsRL/`.

## What gets installed

- **BepInEx**, a third-party mod loader, extracted next to `Among Us.exe` (`BepInEx/`, `dotnet/`, `winhttp.dll`, `doorstop_config.ini` and a few text files). It hooks the game through `winhttp.dll`; under Proton the Steam launch option `WINEDLLOVERRIDES="winhttp=n,b" %command%` makes the game load it. Take it from its official build site ([builds.bepinex.dev](https://builds.bepinex.dev/projects/bepinex_be)) and treat it like any mod loader. This project is not affiliated with it.
- **The mod**: one file, `BepInEx/plugins/AmongUsRL.dll`. `scripts/install_mod.sh` builds it from the source in `mod/` with the .NET SDK and copies it there. The repository ships no prebuilt binaries.
- **The Python package** never modifies the game's files. Installing the mod is a separate step you run yourself.

To uninstall the mod, delete `BepInEx/plugins/AmongUsRL.dll` and, if you want, `BepInEx/amongus-rl/` and `BepInEx/config/dev.amongus-rl.mod.cfg`. To remove BepInEx, delete the files you extracted and the launch option.

## Network

- The mod listens on TCP `127.0.0.1` only (loopback), port 7777 or `AMONGUSRL_PORT`. Other machines cannot reach it. A web page in your browser could still send a request to `127.0.0.1`: the mod closes any connection that sends an HTTP request line or header, and any connection that sends 8 invalid lines in a row.
- The `screenshot` diagnostic writes only into `BepInEx/amongus-rl/screenshots/`; it keeps just the file name of the path it is given.
- It opens no outbound connection. Its source has no HTTP client, no outgoing socket, no process launching, no native imports and no dynamic assembly loading.
- The socket has **no authentication**. While the game runs with the mod, any program on the same machine, of any user, can connect and send every command the test suite uses, including lab commands (teleport or kill a player, force roles, complete tasks) and `screenshot`, which writes a PNG wherever the game can write. Do not forward the port, and close the game when you are not using it.
- The game's own networking is unchanged: a Local-mode room uses the game's UDP ports 22023 and 22024. Only when you run several copies does the launcher shift those two ports per copy (see [What the Python side writes and runs](#what-the-python-side-writes-and-runs)).

## Where the mod operates

A safety lock, checked every 0.5 s, decides whether the mod may act:

| Situation | Result |
|---|---|
| Local mode, Practice (Freeplay), menus and lobbies | allowed |
| Online play where every host of the selected server region (its ping server and server addresses) is loopback (`localhost`, `127.*`, `::1`), a private IPv4 network (`10.*`, `172.16.*` to `172.31.*`, `192.168.*`; IP addresses only, not names) or listed in `[Safety] AllowedHosts` | allowed |
| Any other online server, the official ones included | blocked |
| The server cannot be identified or verified | blocked ("when in doubt, block") |
| The game's mod stamp could not be shown (or `ShowText` is on with an empty text) | blocked |

While blocked, the mod answers every request with `blocked: <reason>`, moves no player, injects no mouse input, runs none of its automatic aids, restores the configured values and normal speed, draws `LOCKED: <reason>` in the lower-left corner and logs `[lock] mod BLOCKED`. `AllowedHosts` is empty by default. `tests/test_mod_policy.py` checks the lock and the stamp in the source code; there is no automated test of the lock inside the game.

The ban-points option (`IgnoreBanOnLocalServer`, on by default) has its own check: it acts only while every host of the selected server region (its ping server and its game servers) is this computer (`127.*`, `localhost` or `::1`). See [Mod configuration](../reference/mod-config.md).

## The stamp

- The mod turns on the game's own mod stamp (`ModManager.Instance.ShowModStamp()`, the "MOD" crewmate in the upper-right corner), the one Innersloth's mod
  policy asks for during all of gameplay. It checks every second that the stamp is still shown; there is no option to hide it, and if the game refuses, the mod
  locks itself.
- An extra text stamp in the lower-left corner is optional (`[Stamp] ShowText`, off by default), for example for screen recordings. Its default text reads
  `AmongUs-RL | modded game (research mod) | not affiliated with or endorsed by Innersloth`. When the mod is locked, a `LOCKED: <reason>` notice is drawn there
  whatever `ShowText` says.
- The game's stamp is part of what the game draws, so it also shows in the `pixels` observation and in recordings of the game's screen.

## What the mod changes in the game

The mod patches these game methods (Harmony). None changes a rule; most only read.

| Game method | What the mod does there |
|---|---|
| `AmongUsClient.Update`, `HudManager.Update` (fallback) | after each frame: serves requests, times steps, pauses the game between steps, draws the stamp |
| `PlayerPhysics.FixedUpdate` | after each physics tick: applies movement commands, counts the step's ticks, runs the dummies' kill timers |
| `Controller.Update` | writes the virtual pointer into the game's input, only after Python sent a mouse action in this connection |
| `GameStartManager.Update` | `MinPlayers`, only when set above 0 |
| `PlayerBanData.IsBanned`, `PlayerBanData.BanPoints` | `IgnoreBanOnLocalServer` (on by default): keeps the ban points for leaving from growing or blocking a room, only on a loopback server |
| `CosmeticsCache.ClearUnusedCosmetics` | swallows the exception this memory clean-up throws with dummies, which would abort the start of a match |
| `GameManager.RpcEndGame`, `MeetingHud.VotingComplete`, `ChatController.AddChat` | records the winner, the vote result and chat lines (read-only) |
| `Minigame.Begin`, `Minigame.CoStartClose`, `Minigame.ForceClose` | records task durations; arms an assisted task when assistance is on |
| `SpiritGuideRole.SendMessageToSelectedPlayer`, `ShipStatus.SendSpiritGuideMessage`, `SocialMediumFeedSystem.AddImageToFeed` | reads Spirit Guide messages for the observation and keeps those addressed to dummies, which the game would discard; also records who sent each message to whom, for the optional rewards (read-only) |
| `GameData.CompleteTask` | after a dummy Scientist completes a task, calls its role's own `Recharge()`, as the game does for the local Scientist |
| `MeetingHud.VotingComplete` | also: consumes the overrule use of a dummy Judge that overruled in this meeting (`ConsumeOverruleVotesUsage`), as the game does for the local Judge |
| `PlayerControl.MurderPlayer`, `MeetingRoomManager.AssignSelf`, `SabotageSystemType.UpdateSystem`, `DetectiveRole.Interrogate`, `ViperDeadBody.FixedUpdate`, `NoisemakerRole.NotifyOfDeath` | records who killed whom (and kills a Guardian Angel's protection blocked), the body a meeting was called for, who started a sabotage, who a Detective interrogated, a Viper's victim whose body dissolved and a Noisemaker's death alert, for the optional rewards and the debug mode (read-only; never in an observation) |
| `InnerNetServer.StartAsLocalServer`, `InnerNetServer.StartAsServer`, `InnerDiscover.StartAsServer`, `InnerDiscover.StartAsClient`, `InnerNetClient.SetEndpoint`, `InnerNetClient.Connect` | only with several copies of the game (`AMONGUSRL_UDP_OFFSET` set): shifts the local room's UDP ports 22023 and 22024 by the copy's offset before the room opens |
| `ShipStatus.RpcUpdateSystem`, `ShipStatus.UpdateSystem`, `PlayerControl.StartPlayerTracking` | logging only |
| role and meeting methods listed in `Trace.cs` | records calls, only while `trace_log` is on |

Actions go through the game's own code paths; see [Architecture](architecture.md#how-actions-reach-the-game).

## What the mod writes

All inside `BepInEx/` in the game folder; nothing is sent anywhere.

- The BepInEx log (`BepInEx/LogOutput.log`), including a line with the current state about every 2 s.
- The config file `BepInEx/config/dev.amongus-rl.mod.cfg`.
- `BepInEx/amongus-rl/task_durations.jsonl`: one line each time a task minigame opens and closes (UTC timestamp, task type and category, steps before and after, seconds open, whether the mod closed it, whether Python was connected, the time scale). It is written whenever the mod is loaded, also when you play by hand, and is used to calibrate the assisted level.
- A PNG, only when a client sends the `screenshot` operation, at the path it gives.

## What the Python side writes and runs

- `GameLauncher` and `scripts/launch_game.py` start the game through Proton (plus Xvfb for the `headless` and `offscreen` modes) and stop it. For `small` and `offscreen` they save Unity's window-size keys from the game's Wine registry and restore them on close; two small files (`amongus-rl-xvfb.pid`, `amongus-rl-screen-prefs.json`) live in the system's temporary folder meanwhile.
- With several copies of the game, the launcher copies the game's Wine prefix to `~/.cache/amongus-rl/prefix_<n>` (about 0.4 GB each; `AMONGUSRL_CACHE` changes the folder), and passes each copy its offset in `AMONGUSRL_UDP_OFFSET`. The mod then shifts the local room's UDP ports 22023 and 22024 by that offset (`LocalPorts.cs`). See [Several copies](../running/multiple-copies.md).
- The optional LLM chat (`amongus_rl.llm`, used only if you create an `LLMChat`) sends each prompt over HTTP to the server you configure (by default a local one: Ollama at `http://127.0.0.1:11434`, or `http://127.0.0.1:8080/v1` for OpenAI-compatible servers). The prompt holds only what that player can know. With `backend="openai"`, the key you pass as `api_key` (or the `AMONGUSRL_LLM_API_KEY` environment variable) is sent to that server as a bearer token. `OPENAI_API_KEY` is not read.
- Models saved by Stable-Baselines3 (`.zip`, loaded by `eval_ppo.py` and `load_model`) are unpickled when loaded, which can run code: load only model files you trust.
- Scripts write their outputs to `measurements/` by default (not in git), including the map geometry in `measurements/maps/`. Match recordings go where you ask (`record_dir`).
- Screen captures (`pixels`, `scripts/audit_observation.py`, screenshots) may show in-game names. The environment's default `player_names="generic"` renames every player through the game; check images before you share them.

## Check it yourself

```bash
grep -rnE "HttpClient|WebClient|UnityWebRequest|Process\.Start|DllImport|Assembly\.Load|new TcpClient|new Socket|UdpClient" mod/AmongUsRL --include=*.cs   # prints nothing
grep -n "TcpListener" mod/AmongUsRL/Plugin.cs                  # the only socket: IPAddress.Loopback
grep -rn "File\.\|CaptureScreenshot" mod/AmongUsRL --include=*.cs   # the only file writes
uv run pytest tests/test_mod_policy.py tests/test_mod_defaults.py   # stamp, lock and safe defaults
dotnet build mod/AmongUsRL -c Release -p:AmongUsDir="$HOME/.local/share/Steam/steamapps/common/Among Us"   # build it from the source
```
