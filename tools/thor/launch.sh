#!/usr/bin/env bash
set -euo pipefail
# MangoHud 0.8.4 crashes in wl_keyboard_keymap when a virtual keyboard disconnects.
unset MANGOHUD
export LD_PRELOAD="${LD_PRELOAD:-}"
LD_PRELOAD="${LD_PRELOAD//libMangoHud_shim.so/}"
root=$(cd "$(dirname "$0")" && pwd)
cd "$root/bin"
export MCLA_GAME_DATA="$root/gamedata"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-1}"
export SDL_VIDEO_DRIVER="${SDL_VIDEO_DRIVER:-wayland}"
# Thor rsinput uses BTN_NORTH for the top button and BTN_WEST for the left.
# SDL3 includes the controller name CRC in the GUID, unlike the session mapping.
export SDL_GAMECONTROLLERCONFIG="0300b605202000000130000001000000,AYN Odin2 Gamepad,a:b0,b:b1,x:b3,y:b2,back:b6,guide:b8,start:b7,leftstick:b9,rightstick:b10,leftshoulder:b4,rightshoulder:b5,dpup:b11,dpdown:b12,dpleft:b13,dpright:b14,leftx:a0,lefty:a1,rightx:a3,righty:a4,lefttrigger:a2,righttrigger:a5,platform:Linux,
${SDL_GAMECONTROLLERCONFIG:-}"
export LD_LIBRARY_PATH="$PWD:/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# SDL loads these by soname on NixOS.
for name in wayland libdecor libxkbcommon vulkan-loader alsa-lib libpulseaudio pipewire systemd dbus libdrm libxcb libx11 curl; do
    for dir in /nix/store/*-"$name"-[0-9]*/lib; do
        [[ -d $dir ]] || continue
        LD_LIBRARY_PATH+=":$dir"
    done
done
# Snapdragon 8 Gen 2: keep the prime core available to the system. The
# efficiency cluster can take audio, I/O and other background workers.
mobile=()
if [[ ${LARECOMP_MOBILE:-1} == 1 ]]; then
    taskset -pc 0-6 "$$" >/dev/null
    mobile=(
        --larecomp.fps_limit=30
        --larecomp.mcla_gpu_resolution_scale="${LARECOMP_SCALE:-0.75}"
        --larecomp.mcla_gpu_msaa=off
        --larecomp.mcla_gpu_shadow_resolution=game
        --larecomp.mcla_gpu_shadow_filter=game
        --larecomp.mcla_gpu_ao=off
        --larecomp.mcla_gpu_ssr=off
        --larecomp.mcla_gpu_volumetrics=off
        --larecomp.perf_fast_vehicle_shadows=true
    )
fi
exec ./larecomp --game_data_root="$MCLA_GAME_DATA" --larecomp.shader_pack_threads=3 "${mobile[@]}" "$@"
