{ pkgs ? import <nixpkgs> {} }:
with pkgs;
(mkShell.override { stdenv = llvmPackages_23.stdenv; }) {
  nativeBuildInputs = [ patch vulkan-tools directx-shader-compiler cmake ninja pkg-config python3 perl nasm llvmPackages_23.lld llvmPackages_23.llvm ];
  buildInputs = [ sdl3 vulkan-loader vulkan-headers libxcb libx11 libxrandr libxi libxcursor libxext libxscrnsaver libxtst libxfixes libxkbcommon libGL libdecor wayland-protocols wayland-scanner wayland alsa-lib libpulseaudio zlib libxml2 openssl curl ];
  DXC_ROOT = "${directx-shader-compiler}";
  LD_LIBRARY_PATH = "/run/opengl-driver/lib:" + lib.makeLibraryPath [ stdenv.cc.cc.lib vulkan-loader sdl3 curl libpulseaudio alsa-lib libGL wayland libdecor libxkbcommon libx11 libxext libxrandr libxi libxcursor libxfixes libxscrnsaver ];
}
