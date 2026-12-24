#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root/bin"
export MCLA_GAME_DATA="$root/gamedata"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-1}"
export SDL_VIDEO_DRIVER="${SDL_VIDEO_DRIVER:-wayland}"
export LD_LIBRARY_PATH="$PWD:/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# SDL loads these by soname on NixOS.
for name in wayland libdecor libxkbcommon vulkan-loader alsa-lib libpulseaudio pipewire systemd dbus libdrm libxcb libx11 curl; do
    for dir in /nix/store/*-"$name"-[0-9]*/lib; do
        [[ -d $dir ]] || continue
        LD_LIBRARY_PATH+=":$dir"
    done
done
exec ./larecomp --game_data_root="$MCLA_GAME_DATA" --larecomp.shader_pack_threads=3 "$@"
