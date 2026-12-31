# Contributing

How to set up a development copy, run the checks the CI runs, work on the documentation site and the mod, and the conventions every change must respect.

## Development setup

You need uv and Python 3.11 or newer (`.python-version` pins 3.11). Nothing here needs the game.

```bash
git clone https://github.com/Albuquerque-David/amongus-rl.git
cd amongus-rl
uv sync                 # the package plus the dev group (pytest, ruff, the visualisation and TensorBoard libraries)
uv sync --all-extras    # also the viz, tb and train extras (Stable-Baselines3, sb3-contrib, PyTorch CPU build)
```

Use `uv add` and `uv remove` to change dependencies, so `pyproject.toml` and `uv.lock` stay in step.

## Tests and lint

```bash
uv run pytest -q                              # the whole suite, on the fake mod
SDL_VIDEODRIVER=dummy uv run pytest -q        # on a machine without a display, as the CI does
uv run pytest tests/test_env.py -q            # one file
uv run ruff check                             # lint; `--fix` applies the safe fixes (import order...)
uv lock --check                               # uv.lock matches pyproject.toml
```

Ruff's rules live in `pyproject.toml` (`E4`, `E7`, `E9`, `F`, `B`, `I`; lines up to 250 characters).

What the suite covers:

| Area | Files |
|---|---|
| PettingZoo and Gymnasium conformance (`parallel_api_test`, `parallel_seed_test`, `check_env`), resets, rewards | `test_env.py`, `test_observation.py` |
| Observation: map layers, field of view, `pixels`, Spirit Guide messages, bodies | `test_observation.py`, `test_localmap.py`, `test_mapgeo.py` |
| Optional observation keys (`extra_obs`: vitals, pet) and the `pets` option | `test_extra_obs.py` |
| Action space and mask, ghosts, semantic choices | `test_actions.py` |
| Optional reward terms (`intermediate_rewards`) and the no-leak rule | `test_rewards.py` |
| LLM chat: clients, what the model is given, wrappers, `PlayerBot(chat="llm")` (fake servers, no network) | `test_llm.py` |
| Assistance, director, launcher modes, strict and realtime time | `test_assist.py`, `test_director.py`, `test_launcher.py`, `test_realtime.py` |
| Bots API, names, metrics, training loops, debug mode, PPO example rewards | `test_botapi.py`, `test_names.py`, `test_metrics.py`, `test_training.py`, `test_debug.py`, `test_crew_task_env.py` |
| PPO example: the policy trains, saves, loads and acts (needs the `train` extra; skipped without it) | `test_example_training.py` |
| The other training examples train a few steps on the fake mod and save their model (needs the `train` extra; skipped without it) | `test_algorithm_examples.py` |
| Wire format | `test_protocol.py` |
| The generated reference is up to date; the fake mod sends only documented fields; the example pages match their scripts | `test_spaces_doc.py`, `test_example_docs.py` |
| The mod's source: safe defaults, stamp and safety lock, pause policy, no `HudManager.Instance` | `test_mod_defaults.py`, `test_mod_policy.py`, `test_mod_pause_policy.py` |

No test runs the real game. A change to the mod's behaviour has to be checked in the game by hand (for example a bot match with `scripts/npc_match.py`); say in your pull request what you checked.

## Continuous integration

`.github/workflows/ci.yml` runs on pushes to `main` and to [branches named by type](#branches-and-pull-requests), on every pull request, and by hand:

| Job | What it checks |
|---|---|
| Lint and lockfile | `uv lock --check`, `uv run ruff check`, and a search that fails if a machine path (`/home/<name>/`, `/Users/<name>/`, `C:\Users\<name>`) or an e-mail address is in any file |
| Training examples (no game) | the PPO example's policy (PPO and RecurrentPPO with the image extractor) trains, saves, loads and acts on a dummy environment: `uv run --extra train pytest tests/test_example_training.py`; the other [examples](../training/examples.md) train a few steps on the fake mod: `uv run --extra train pytest tests/test_algorithm_examples.py` |
| Tests (Python 3.11 and 3.12) | `uv sync` and `uv run pytest -q` on the fake mod, which includes the generated-reference check |
| Documentation site | `npm ci` and `npm run build` in `docs/` (fails on any broken link, anchor or image), then serves the built site and checks that every page in the sitemap answers |
| Open the pull request | only on pushes to those branches, after the jobs above pass: opens a pull request to `main` if the branch has none |
| Publish the documentation | only on pushes to the default branch, after the jobs above pass: deploys the site to the repository's GitHub Pages |

To publish the site, set the repository's **Settings > Pages > Source** to **GitHub Actions** once. The CI cannot build the mod: it needs the interop assemblies that BepInEx generates from your copy of the game.

## The generated reference

The [spaces reference](../reference/spaces.md) is generated from the code. After any change to the observation, the state, the actions or their descriptions, regenerate it:

```bash
uv run python scripts/gen_spaces_doc.py           # rewrites docs/content/reference/spaces.md
uv run python scripts/gen_spaces_doc.py --check   # writes nothing; fails if the file is out of date
```

- Never edit `spaces.md` by hand; `tests/test_spaces_doc.py` fails if it differs from what the code generates.
- Field descriptions live in `src/amongus_rl/spec_doc.py` and, for the mod's raw state, in `protocol.STATE_FIELDS` and `protocol.PLAYER_FIELDS`. The generator fails on a field without a description, and the test fails if the fake mod sends an undocumented field.

The [example pages](../training/examples.md) show the code of the example scripts. After changing an example, copy it into its page:

```bash
uv run python scripts/sync_example_code.py           # rewrites the code blocks marked <!-- example-code: examples/<file>.py -->
uv run python scripts/sync_example_code.py --check   # writes nothing; fails if a page is out of date
```

`tests/test_example_docs.py` fails if a page differs from its script.

## The documentation site

The site is Docusaurus 3 in `docs/` (Node.js 20 or newer). Pages are in `docs/content/`, the sidebar in `docs/sidebars.js`.

```bash
cd docs
npm ci            # install the locked dependencies
npm start         # live preview at http://localhost:3000
npm run build     # static site in docs/build/; fails on broken links, anchors or images
npm run serve     # serve the built site
```

The address comes from environment variables, so nothing in the repository names a user or a host; the CI sets them for GitHub Pages.

| Variable | Meaning | Default |
|---|---|---|
| `DOCS_URL` | the site's origin, e.g. `https://<owner>.github.io` | `http://localhost` |
| `DOCS_BASE_URL` | the path under it, e.g. `/amongus-rl/` | `/` |
| `REPO_URL` | the repository, for the GitHub link in the navigation bar | none (no link) |

## Building the mod

You need the .NET SDK 8 and the game with BepInEx 6 installed and started once, so that `BepInEx/interop/` exists. See [Game setup](../getting-started/real-game.md).

```bash
scripts/install_mod.sh                                  # build and copy to the default Steam folder
scripts/install_mod.sh "<game folder>"                  # or set AMONGUS_DIR
dotnet build mod/AmongUsRL -c Release -p:AmongUsDir="$HOME/.local/share/Steam/steamapps/common/Among Us"   # build only
```

- The DLL is `mod/AmongUsRL/bin/Release/net6.0/AmongUsRL.dll`; the script copies it to `BepInEx/plugins/`. Restart the game to load a new build.
- Without `-p:AmongUsDir`, the project uses `$(HOME)/.local/share/Steam/steamapps/common/Among Us` when it exists.
- NuGet sources are in `mod/nuget.config` (nuget.org and the BepInEx feed).
- The log is `BepInEx/LogOutput.log` in the game folder; the [protocol page](../reference/protocol.md) lists its tags.

## Project conventions

- **English** for everything published: code, comments, log messages, errors, documentation.
- **No personal data or machine-specific paths** in any file (code, configs, docs, tests, CI, lockfiles): no absolute home paths, user names, e-mail addresses, hostnames or tokens. Configurable paths come from a parameter, an environment variable or an MSBuild property with a generic default (`~`, `$(HOME)`, the default Steam folder). Outputs go to `measurements/` or another ignored folder. Before committing, search the files git would see (tracked and new, not ignored):

  ```bash
  git grep -nIF --untracked "$HOME"    # prints nothing
  ```

  Search for your user name and e-mail address the same way.
- **The game is the original; the mod is only a bridge.** The mod reads the state and applies actions through the game's own code paths, reads every rule value from the game or the room (never an invented constant), and leaves unavailable (mask `false`) what it cannot do faithfully. When you change the mod, review [Rules and lab shortcuts](../environment/rules-and-lab-shortcuts.md).
- **Lab shortcuts are optional, off by default and listed** on that page; `tests/test_mod_defaults.py` locks the defaults.
- **Actions are a human player's, mouse included.** No mod shortcut completes a task, votes or calls a meeting outside the assistance levels and tests.
- **The action space covers every action** of every role and state (ghosts, sabotage, vents, role abilities); the mask filters what is valid at each step.
- **Observations hold only what a human player could see or know.**
- **uv only**, never pip. Training libraries stay in `examples/` and the `train` extra, outside the core package.
- **Keep the generated reference up to date** (a test checks it). A change to the observation, the actions or the reward becomes a new environment version (`amongus_v2`).
- **Keep the mod and `protocol.py` in step**: `PROTOCOL_VERSION`, button, sabotage and vent names, the move vectors, and a description in `protocol.STATE_FIELDS` or `PLAYER_FIELDS` for every new state field. A new query must not let game time pass (stay out of `Ticker.ReleasingOps`); an operation that changes the room or the world must be in it (`tests/test_mod_pause_policy.py`). In the mod, get the HUD with `Acts.Hud()`, never `HudManager.Instance`.
- **Never commit files from the game or derived from it**: the interop assemblies, the map geometry, recordings or screenshots that show in-game names.
- **Keep the non-affiliation notice** wherever the project presents itself. See [Responsible use](responsible-use.md).

## Branches and pull requests

Nobody pushes to `main`: every change gets there through a pull request whose checks passed, and the maintainer decides what is merged.

- **With write access**, name the branch `<type>/<short-name>`, with a type from the table below, such as `feat/player-bot` or `fix/closed-doors`. Each push runs the
  CI, and when every check passes the CI opens the pull request. A branch with another name gets neither until you open its pull request by hand.
- **Without write access**, fork the repository and open the pull request from your fork. The CI runs on it, after the maintainer's approval if it is your first.

The CI can open pull requests only while **Settings > Actions > General > Allow GitHub Actions to create and approve pull requests** is on. On a pull request that it
opened, GitHub may ask the maintainer to approve a second run of the same checks.

## Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <summary>`, with the summary in the imperative, lower case, no final
period, up to about 72 characters. A body after a blank line explains what changed and why, when that is not obvious.

| Type | For |
|---|---|
| `feat` | a new feature (an observation, an action, a reward term, a script option...) |
| `fix` | a bug fix |
| `docs` | documentation only |
| `test` | tests only |
| `refactor` | a code change that neither fixes a bug nor adds a feature |
| `perf` | a speed-up |
| `build` | the build, dependencies, `pyproject.toml`, `uv.lock`, the mod's `.csproj` |
| `ci` | the CI workflow |
| `chore` | anything else (repository housekeeping) |

Scopes name the part of the project: `env`, `mod`, `fake-mod`, `launcher`, `rewards`, `bots`, `examples`, `scripts`, `docs`. A change that breaks the API or the
protocol adds `!` after the type or scope (`feat(env)!: ...`) and a `BREAKING CHANGE:` line in the body.

```text
fix(launcher): close every Wine process of a copy on stop
docs(training): add the multi-agent PPO page
feat(mod)!: shift the local room ports per copy
```
