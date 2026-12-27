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
board=$(tr -d '\0' < /proc/device-tree/model)
if [[ $board == *MANGMI* ]]; then
    # SPI joypad: hat D-pad, right stick on axes 2/3, triggers on 4/5.
    export SDL_GAMECONTROLLERCONFIG="1c0087ab014000002904000000010000,MANGMI Pocket Max Joypad,platform:Linux,a:b0,b:b1,x:b3,y:b2,leftshoulder:b4,rightshoulder:b5,back:b6,start:b7,guide:b8,leftstick:b9,rightstick:b10,paddle1:b11,paddle2:b12,misc1:b13,leftx:a0,lefty:a1,rightx:a2,righty:a3,lefttrigger:a4,righttrigger:a5,dpup:h0.1,dpdown:h0.4,dpleft:h0.8,dpright:h0.2,
${SDL_GAMECONTROLLERCONFIG:-}"
else
# Thor rsinput uses BTN_NORTH for the top button and BTN_WEST for the left.
# SDL3 includes the controller name CRC in the GUID, unlike the session mapping.
export SDL_GAMECONTROLLERCONFIG="0300b605202000000130000001000000,AYN Odin2 Gamepad,a:b0,b:b1,x:b3,y:b2,back:b6,guide:b8,start:b7,leftstick:b9,rightstick:b10,leftshoulder:b4,rightshoulder:b5,dpup:b11,dpdown:b12,dpleft:b13,dpright:b14,leftx:a0,lefty:a1,rightx:a3,righty:a4,lefttrigger:a2,righttrigger:a5,platform:Linux,
${SDL_GAMECONTROLLERCONFIG:-}"
fi
export LD_LIBRARY_PATH="$PWD:/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# SDL and ThinLTO (lld) builds load these by soname on NixOS.
for name in wayland libdecor libxkbcommon vulkan-loader alsa-lib libpulseaudio pipewire systemd dbus libdrm libxcb libx11 curl; do
    for dir in /nix/store/*-"$name"-[0-9]*/lib; do
        [[ -d $dir ]] || continue
        LD_LIBRARY_PATH+=":$dir"
    done
done
for dir in /nix/store/*-gcc-[0-9]*-lib/lib /nix/store/*-gcc-[0-9]*-libgcc/lib; do
    [[ -d $dir ]] || continue
    LD_LIBRARY_PATH+=":$dir"
done
# SM8250 and SM8550: keep the prime core available to the system. The
# efficiency cluster can take audio, I/O and other background workers.
mobile=()
if [[ ${LARECOMP_MOBILE:-1} == 1 ]]; then
    export LARECOMP_MOBILE_WAITS="${LARECOMP_MOBILE_WAITS:-1}"
    export LARECOMP_SIDE_VIEW_1X="${LARECOMP_SIDE_VIEW_1X:-1}"
    export LARECOMP_KEEP_SUN_ATLAS="${LARECOMP_KEEP_SUN_ATLAS:-1}"
    # Default keeps the prime core (7) free for the system; LARECOMP_CPUS=3-7
    # puts the render thread on the big/perf clusters instead.
    taskset -pc "${LARECOMP_CPUS:-0-6}" "$$" >/dev/null
    if [[ $board == *MANGMI* ]]; then
        # Adreno 650 needs the lighter profile.
        mobile_fps=30
        mobile_scale=0.75
    else
        # Measured on the Thor (Linux ARM64, FP16 gamma present, motion blur
        # off, frame_limit_spin=false, LARECOMP_CPUS=0-6): 0.6x (768x432) hits
        # 59.5-61.0 FPS on heavy 3rd St (3,450-4,090d) and wet/night (2,860-2,910d)
        # scenes at ~3,079-3,154 RPM, ~62-66 C on wet/night and 0 frames >2x.
        # Override with LARECOMP_SCALE / a trailing --larecomp.fps_limit.
        mobile_fps=60
        mobile_scale=0.6
    fi
    mobile=(
        --larecomp.fps_limit=$mobile_fps
        --larecomp.mcla_gpu_resolution_scale="${LARECOMP_SCALE:-$mobile_scale}"
        --larecomp.lod_city_scale="${LARECOMP_LOD_CITY:-1.0}"
        --larecomp.lod_traffic_scale="${LARECOMP_LOD_TRAFFIC:-1.0}"
        --larecomp.mcla_gpu_msaa=off
        --larecomp.mcla_gpu_shadow_resolution=game
        --larecomp.mcla_gpu_shadow_filter=game
        --larecomp.mcla_gpu_ao=off
        --larecomp.mcla_gpu_ssr=off
        --larecomp.mcla_gpu_volumetrics=off
        --larecomp.perf_fast_vehicle_shadows=true
        --larecomp.disable_motion_blur=true
        --larecomp.frame_limit_spin=false
    )
fi
exec ./larecomp --game_data_root="$MCLA_GAME_DATA" --larecomp.shader_pack_threads=3 "${mobile[@]}" "$@"
