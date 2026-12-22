<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# PAIR 1.2.0+local.202612220809 — Ubuntu install

Built from this checkout with the llama.cpp generation-speed feature
(`docs/llamacpp-metrics.mdx`): llama.cpp is now launched with `--metrics`,
and models show their average generation speed in tok/s in the desktop
app. Display only — routing and scheduling are unchanged.
The desktop performance graph also shows NVIDIA GPU temperatures on Linux,
with an 85°C graph maximum; higher readings remain visible in the legend.
It also shows GPU power draw, scaled to the GPU's maximum configurable power
limit when available.

## Desktop (recommended)

```bash
sudo apt install ./NVPAIR-Setup-1.2.0+local.202612220809-amd64.deb
```

Then launch **NVIDIA Personal AI Router** from the app menu. Quit any
running PAIR install first; the package installs to `/opt/PAIR`.
This local build has a higher package version than the earlier local build, so
Ubuntu recognizes it as an upgrade.

## Headless / terminal interface

The existing headless archives have not been rebuilt with the temperature or
power changes.

```bash
tar -xzf nvpair-services-linux-amd64.tar.gz   # or ...-arm64.tar.gz on aarch64
cd bin
./nvpair-tui
```

`nvpair-tui` supervises its own broker — nothing else needs to run.
Do not run the TUI and the desktop app at the same time on one machine.

## Pairing the three systems

1. Install the same build on all three machines.
2. On the first machine, invite a peer from the cluster settings and enter
   the six-digit PIN on the invited machine (or use the TUI's pairing
   flow). Repeat for the third machine.
3. Install/start llama.cpp on each node, load the model, and generate
   tokens. The tok/s value appears next to the model in the desktop app after
   two active slot samples or a completed-generation counter sample. The
   average excludes idle time, stays visible after unloading, and includes
   subsequent generation until the engine stops or restarts.

Notes:

- Renamed model folders under `~/.llamacpp` are fine: speeds are keyed by
  the id the llama.cpp router reports, per node, never by folder name.
- If a model was renamed while the server was running, restart the engine
  so the router re-discovers it.
- Nodes running an older PAIR build, or a llama.cpp started without
  `--metrics`, simply show no speed.
