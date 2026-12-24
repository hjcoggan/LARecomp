# Native Linux ARM64 on NixOS

This local branch starts at LARecomp v1.0.1. Its sibling checkout
`../LAR-RXSDK` is pinned to the release recipe's commit
`f1ac211f20ba0c8f0f2daeea7d5f25b612a38f9b`. Both repositories need their
recursive submodules. The wrapper uses the machine's Nixpkgs via nix-shell,
Clang 23 and native DXC for both host shaders and runtime shader packs.
The tested Nixpkgs provided Clang 23.1.5 and DXC 1.10.2611. The build uses
Vulkan, baseline CPU settings and no DLSS, FidelityFX downloads or ThinLTO.

Run from this directory. Set JOBS to change the default of 10 parallel jobs.

- `./linux-arm64 check` builds the SDK tool, runs the texture byte-order and
  crash trap tests, and compiles the host subset used by upstream's archive
  build, the Plume renderer and the SDK Vulkan driver. This local check
  produces no distributable package and omits game-dependent sources.
- `./linux-arm64 configure` prepares the full build tree without running codegen.
- Place the extracted Complete Edition files in `../MCLA_Game_Files/`.
  Keep the entire disc directory structure, with `default.xex` and the
  `xarchive_*.rpf` files directly in that folder. Linux filenames are case-sensitive.
- `./linux-arm64 build` runs code generation and builds the game from source.
- `./linux-arm64 run` launches it with the data directory set. Extra arguments
  go to the game.

The SDK writes libraries to a shared output directory. Run one build at a time.

## Deploy to Thor

After building, run `tools/thor/deploy.sh` with the handheld connected over
USB. It uses the `thor-usb` SSH alias by default. It stages the runtime from
the build manifest and copies the extracted game data into
`~/Games/larecomp/gamedata`. It excludes the local User directory and preserves
remote caches. Stop the game before replacing its runtime.

Launch **Midnight Club: Los Angeles – Complete Edition** from Nova. The first
start builds shaders on the device. To do that step separately, run
`ssh thor-usb 'cd ~/Games/larecomp && ./launch.sh --build_shader_packs'`.
Nova logs to `~/.local/state/nova/logs/larecomp.log` on the handheld.
The native executable relies on the Nix runtime libraries present on this
Thor, including Turnip, SDL's Wayland dependencies and the Nix dynamic loader.

The Thor launcher uses the SDL3 GUID observed on the handheld for Xbox
positions (bottom A, right B, left X, top Y). The session's older GUID falls
back to swapped X and Y on this SDL build. The launcher also disables the
Nova MangoHud overlay for this game because version 0.8.4 crashed in its
Wayland keyboard handler during virtual keyboard input.

## Thor power settings

The Thor launcher defaults to a 30 FPS cap and 960×540 internal rendering
on the 1920×1080 panel. It disables host MSAA, extra ambient occlusion,
screen-space reflections and volumetric lighting. It retains the game's
shadow maps and reduces the detail used to cast vehicle shadows.
The game can use CPUs 0–6 on the Snapdragon 8 Gen 2, leaving the prime core
out of its affinity mask. These changes are per game and leave fan control,
thermal limits and system clocks alone.

Set `LARECOMP_SCALE` to `1.0` in the Nova game's environment for 1280×720,
or set `LARECOMP_MOBILE` to `0` to use the original graphics settings and
Nova's CPU mask. Restart the game after changing either value. The scale
is relative to the original 720p game. The mobile options are passed on
each launch, so in-game changes to those options may reset on restart.
