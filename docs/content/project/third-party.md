# Third-party components

The software this project uses, with versions and licences. Apart from the site's fonts (see [Fonts](#fonts)), the repository redistributes none of it: you download each component from its official source, and package managers fetch the libraries. Versions marked "locked" are the ones resolved in `uv.lock`; licences are those declared in each package's own metadata.

## Game and mod loader

| Component | Version | Licence | Use |
|---|---|---|---|
| Among Us (Innersloth, Steam app 945360) | v19.1s (Unity 2022.3.44f1) | proprietary | the game. Your own copy; turn off automatic updates so the version stays the one the mod was built against |
| BepInEx 6, IL2CPP, Windows x64 ([builds](https://builds.bepinex.dev/projects/bepinex_be)) | `6.0.0-be.793` | LGPL-2.1-only | the mod loader, extracted next to `Among Us.exe`. The Windows build is used on Linux too, since the game runs under Proton |
| HarmonyX (bundled with BepInEx) | 2.10.2 | MIT | patches the game's methods |
| Il2CppInterop (bundled with BepInEx) | 1.5.3 | LGPL-3.0-only | generates the interop assemblies (`BepInEx/interop/`) the mod compiles against |

## Running on Linux

| Component | Use | Licence |
|---|---|---|
| Steam | installs and starts the game | proprietary |
| Proton (Experimental) | runs the Windows game on Linux; `GameLauncher` looks for `Proton - Experimental`, or the folder in `AMONGUS_PROTON` | see the Proton project; it bundles Wine and other components under their own licences |
| Xvfb | the virtual screen of the `headless` and `offscreen` modes | MIT/X11-style (X.Org); see your distribution's package |
| `wmctrl` | arranges the windows in `scripts/watch_parallel.py` | see your distribution's package |
| A language-model server (optional: [Ollama](https://ollama.com) or any OpenAI-compatible server) and a model | only for the LLM chat (`amongus_rl.llm`, which uses Python's standard library to reach it); the default model name is `qwen2.5:3b` | see each server's and each model's own licence |

## Building the mod and the tools

| Component | Version | Licence | Use |
|---|---|---|---|
| .NET SDK | 8.0 | MIT | builds the mod (target `net6.0`) and `tools/interop-dump` (target `net8.0`) |
| `BepInEx.Unity.IL2CPP` (NuGet, from the BepInEx feed in `mod/nuget.config`) | `6.0.0-be.*`, resolves to `6.0.0-be.793` | LGPL-2.1-only | compile-time reference of the mod (brings HarmonyX and Il2CppInterop); not copied into the build |

## Python

Python 3.11 or newer (PSF License). Install with uv, which also resolves the transitive dependencies listed in `uv.lock`.

| Package | Locked | Licence | Installed with |
|---|---|---|---|
| [Gymnasium](https://gymnasium.farama.org) | 1.4.0 | MIT | core |
| [PettingZoo](https://pettingzoo.farama.org) | 1.27.0 | MIT | core |
| NumPy | 2.4.6 | BSD-3-Clause (with bundled parts under 0BSD, MIT, Zlib, CC0-1.0) | core |
| PyYAML | 6.0.4 | MIT | core |
| pygame | 2.6.1 | LGPL | `viz` extra, `dev` group |
| seaborn | 0.13.2 | BSD | `viz` extra, `dev` group |
| Plotly | 7.2.0 | MIT | `viz` extra, `dev` group |
| Kaleido | 1.5.2 | MIT | `viz` extra, `dev` group |
| Pillow | 13.0.0 | MIT-CMU | `viz` extra, `dev` group |
| TensorBoard | 2.22.0 | Apache-2.0 | `tb` extra, `dev` group |
| tensorboardX | 2.6.5 | MIT | `tb` extra, `dev` group |
| [Stable-Baselines3](https://stable-baselines3.readthedocs.io) | 2.9.2 | MIT | `train` extra |
| [sb3-contrib](https://sb3-contrib.readthedocs.io) | 2.9.2 | MIT | `train` extra |
| PyTorch (CPU build, from the PyTorch index set in `pyproject.toml`) | 2.15.0 | several (Apache-2.0, BSD-2-Clause, BSD-3-Clause, MIT and others; see the package metadata) | `train` extra |
| pytest | 9.2.0 | MIT | `dev` group |
| Ruff | 0.17.8 | MIT | `dev` group |

uv itself: see its documentation for the licence.

## Fonts

The site serves its own copy of three fonts, from `docs/static/fonts/` (latin subset, WOFF2), each with its licence file next to it. They are the only third-party files the repository contains.

| Font | Licence | Use |
|---|---|---|
| [Atkinson Hyperlegible Next](https://github.com/googlefonts/atkinson-hyperlegible-next) | SIL Open Font License 1.1 | text |
| [Atkinson Hyperlegible Mono](https://github.com/googlefonts/atkinson-hyperlegible-next-mono) | SIL Open Font License 1.1 | code |
| [Chakra Petch](https://github.com/m4rc1e/Chakra-Petch) | SIL Open Font License 1.1 | headings |
