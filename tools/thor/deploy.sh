#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
host=${1:-thor-usb}
build=out/linux-arm64
dest=Games/larecomp
manifest="$build/install-manifest.json"
[[ $(ssh "$host" 'uname -m') == aarch64 ]]
ssh "$host" "mkdir -p $dest/{bin,gamedata,logs}"
# The game's build manifest also includes files copied by post-link actions.
mkdir -p out/thor
jq -r '.stage[] | .from | sub("/\\*\\*$"; "/")' "$manifest" > out/thor/files
rsync -aLr --files-from=out/thor/files "$build/" "$host:$dest/bin/"
rsync -a --exclude=/User/ ../MCLA_Game_Files/ "$host:$dest/gamedata/"
nix-shell --run 'python3 -c "from pathlib import Path; b=Path(\"src/larecomp.ico\").read_bytes(); Path(\"out/thor/logo.png\").write_bytes(b[b.index(bytes.fromhex(\"89504e470d0a1a0a\")):])"'
rsync -a tools/thor/{launch.sh,game.json} out/thor/logo.png "$host:$dest/"
