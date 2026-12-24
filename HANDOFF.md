# Handoff — LARecomp native ARM64 Linux (Thor / Mangmi)

Written 2026-12-24. The Thor and Mangmi are being moved to be plugged directly
into the gaming-pc; this session ends here and work continues from a new
session orchestrated on the gaming-pc.

## Objective

Run LARecomp v1.0.1 (Midnight Club: Los Angeles – Complete Edition, Xbox 360
dump, title ID `545407F8`) natively on ARM64 Linux. Thor (AYN Thor, SM8550 /
Adreno 740, NixOS, Sway/Wayland) is the testbed. Mangmi Pocket Max (Adreno 650)
support is deferred — "another day" — but the code paths for it are kept
dormant and must not regress the Thor.

## State at handoff

- Repo: `/home/heath/Projects/LARecomp`, branch `linux-arm64`, working tree
  **clean**, HEAD `540b813a` "NEON constant/texture paths and mobile waits for
  ARM64; compact descriptor sets for 4-set devices".
- Local build: `out/linux-arm64/larecomp` (Dec 24 17:44, md5
  `dd7c400d16a33ae9a5ab98a528513ad1`).
- Devices were **unreachable at handoff time** (SSH timeouts to both
  `thor-usb` 10.56.0.1 and `mangmi-usb` 10.55.0.1 — expected, they are being
  re-plugged). Last verified live state, minutes earlier: Thor running the
  deployed binary (PID 365670, ~141% CPU, 45% RAM, 0 startup errors).
- Previous commits: `f6302001` (30 FPS Snapdragon profile), `57241d15`
  (SDL3 Xbox button positions, MangoHud keymap crash fix).

## What works on the Thor

- Native ARM64 build, Vulkan/Turnip, DXC-compiled shaders (2,056), Wayland
  via SDL3. Game reaches title screen; profile `Heath` saved; driving,
  acceleration, reverse, steering, menu navigation tested. Controls match
  Xbox 360 physical layout (bottom=A, right=B, left=X, top=Y).
- Mobile profile (`tools/thor/launch.sh`): 30 FPS cap,
  `mcla_gpu_resolution_scale=0.75` (~540p), MSAA/SSR/SSAO/volumetrics off,
  `taskset 0-6`, `LARECOMP_MOBILE_WAITS=1`. Fan fell 6,705 → ~3,300 RPM,
  temps ~63–69 °C at menu/idle.
- NEON hot paths verified against scalar fallbacks on the Thor:
  4 KB constant-bank swap (`src/gpu/constants.cpp`), 64-byte draw constant
  copy (`src/gpu/draw_constant_copy.h`), texture-decode swap runs
  (`src/gpu/texture_decode.cpp`). Startup self-test passes: 1,500 random
  levels, 3,000 decodes, all bytes equal (~81 ms).
- Unit tests pass: `larecomp_draw_constant_copy_test`,
  `larecomp_draw_bank_address_test`, `larecomp_render_wait_rules_test`
  (339 checks, 0 failures), under `out/linux-arm64/src/gpu/`.

## Mangmi (deferred, dormant)

- Adreno 650, Turnip `maxBoundDescriptorSets = 4`. Upstream required 5, so
  LARecomp failed startup there.
- `src/gpu/backend_vulkan.cpp`: requirement lowered to `>= 4` on Linux/aarch64.
- Compact descriptor-set patch: `cmake/plume-compact.patch` +
  `cmake/CompactPlume.cmake` + `src/gpu/compact_sets.h` patch the Plume
  Vulkan backend at build time. **Gate is `limit == 4` only** (5–7 sets
  fall through to upstream). A first version that engaged for any layout
  over the limit broke the Thor's legitimate 8-set SSR layout
  (`ssr rt layout` failure) — fixed in `540b813a`. The compact path has
  **never run on hardware**; do not remove it, do not let it regress Thor.

## Performance findings (Dec 24 profiling, Thor, menu/idle)

The Thor is **pacing-limited, not hardware-limited** at the 30 FPS cap.
A "100× efficiency" goal is not physically reachable; measured:

| Metric | Value |
|---|---|
| Frame budget | 33.3 ms |
| Render-thread busy | ~19–30 ms/frame |
| Pacing idle (`sleep_until` in `FlushDeferredPresent`) | ~11 ms/frame |
| GPU waits (fences/present/acquire) | 0.1–0.3 ms/frame |
| GPU time | 12–18 ms/frame |
| Draws | ~4,800/frame, all prepared + recorded, 0 culled/skipped |
| Per-draw CPU | ~4 µs |

- The "present and submit" ~36% of CPU timing was the pacing hold inside
  `Renderer::ExecutePresent` → `FlushDeferredPresent(wait=true)` →
  `WaitForPresentDeadline` → `sleep_until` (`src/gpu/present_schedule.cpp`).
  Not waste; `vkQueuePresent` itself is 0.08–0.16 ms.
- ~4,400 of 4,800 draws are depth-only shadow-cascade views. Per-draw paths
  (fetch memo in `Scene::FillTextureTables`, geometry-cache regions,
  `DrainInvalidations` early-out) are already memoized; no redundant-work
  bug found. `kFramesInFlight = 2` (`src/gpu/frame.h`) was already
  considered upstream; GPU waits are too small for a deeper ring to help.

Realistic next steps (in priority order):

1. **Driving profile** — all numbers above are menu/attract mode; racing may
   differ. Re-run `mcla_gpu_cpu_timing` + `mcla_gpu_pass_timing` while
   driving.
2. **60 FPS headroom test** — raise `fps_limit` to see where CPU/GPU
   actually saturate; establishes the real ceiling.
3. **Shadow-draw frustum culling prototype** — only plausible large win:
   host-side culling of guest-issued shadow draws (currently `culled 0`).
   Needs per-draw bounds; measure draw-count drop before/after. Unproven.

## Build / test / deploy

```sh
# Build (Nix, one at a time)
nix-shell --run 'ninja -C out/linux-arm64 -j8 larecomp'

# Unit tests
out/linux-arm64/src/gpu/larecomp_draw_constant_copy_test
out/linux-arm64/src/gpu/larecomp_draw_bank_address_test
out/linux-arm64/src/gpu/larecomp_render_wait_rules_test

# Deploy to Thor (stops nothing itself — stop the game first)
tools/thor/deploy.sh            # host defaults to thor-usb

# Launch / profile on Thor
ssh thor-usb 'cd ~/Games/larecomp && ./launch.sh'
ssh thor-usb 'cd ~/Games/larecomp && ./launch.sh --larecomp.mcla_gpu_cpu_timing=true'
ssh thor-usb 'cd ~/Games/larecomp && ./launch.sh --larecomp.mcla_gpu_pass_timing=true --larecomp.mcla_gpu_pass_timing_frames=900 --larecomp.mcla_gpu_draw_timing=true'
```

Thor layout: `~/Games/larecomp/{bin,gamedata,launch.sh}`, logs in
`~/Games/larecomp/bin/logs/larecomp_0NN.log`. `WAYLAND_DISPLAY=wayland-1`,
Nova launcher. MangoHud is disabled for LARecomp only (crashed in
`wl_keyboard_keymap` on virtual-keyboard input). Game data comes from the
user's dump in `../MCLA_Game_Files/` (Complete Edition only).

## Key files

- `tools/thor/launch.sh` — board branch (Thor/Mangmi), mobile flags,
  `LARECOMP_MOBILE_WAITS` export.
- `src/gpu/constants.cpp`, `src/gpu/draw_constant_copy.h`,
  `src/gpu/texture_decode.cpp` — NEON paths + scalar fallbacks.
- `src/gpu/stream.cpp` — `LARECOMP_MOBILE_WAITS` spin/yield tuning.
- `src/gpu/renderer.cpp` — `ExecutePresent`/`FlushDeferredPresent` (pacing
  hold), `PresentNow`.
- `src/gpu/present_schedule.cpp` — `WaitUntilQpc`/`BlockUntilQpc`
  (Linux: `sleep_until`).
- `src/gpu/scene.cpp` — `OnDraw`, `FillTextureTables` (fetch memo).
- `src/gpu/geometry.cpp` — `PrepareDraw`, `DrainInvalidations`.
- `src/gpu/cpu_timing.h`, `cpu_timing_accounts.h` — render-thread CPU
  accounts (`mcla_gpu_cpu_timing`).
- `src/gpu/frame.h` — `kFramesInFlight = 2`.
- `cmake/plume-compact.patch`, `cmake/CompactPlume.cmake`,
  `src/gpu/compact_sets.h` — 4-set device patch (dormant on Thor).

## Orchestration note

This session ran via T3 Code on the gaming-pc with a local model
(`muse-glimmer-1.5-30b`, single-slot llama.cpp server, `--parallel 1`).
Do not spawn parallel subagents on this machine — concurrent subagents
serialize behind one slot and evict each other's KV cache. Work
sequentially in the main thread. The user will orchestrate directly from
the gaming-pc in the next session.
