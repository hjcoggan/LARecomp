# Blood renderer modules on Linux ARM64

Use the [Blood v0.0.23 Linux ARM64 release](https://github.com/anomalyco/blood/releases/tag/v0.0.23).
Extract the whole archive into `out/blood-kit` so the compiler can find its standard library.
The archive SHA-256 is `d91624e00ac7560d213b17b6e0e44bd147710971a15a4fbd6985bf6efb506d7e`.
Alternatively set `-DBLOOD_EXECUTABLE=/path/to/blood` at configure time.

From a configured ARM64 checkout with guest code already generated, run these commands in `nix-shell`.

```sh
export BLOOD_CC="$(command -v clang)"
(cd blood && ../out/blood-kit/blood test && ../out/blood-kit/blood check && ../out/blood-kit/blood lint)
cmake -S . -B out/linux-arm64 -DLARECOMP_BLOOD=ON
cmake --build out/linux-arm64 --target larecomp larecomp_arm64_property_test
out/linux-arm64/src/gpu/larecomp_arm64_property_test
```

CMake links the generated static archive into Plume and the property test.
The compiler stays on the build host. Set `-DLARECOMP_BLOOD=OFF` to restore the default C++ path.

* Blood generates 88 Vulkan stage/access pairs once on first use. The index combines layout, source, graphics and compute flags. C++ supplies the dynamic fallback stage and retains the original rules if initialization fails.
* The SPIR-V pass mutates a private copy once, only for devices requiring descriptor compaction. A malformed tail returns false and may leave earlier edits in the copy. Discard that copy on failure.
* The ARM64 tests compare both barrier masks against C++ for 512 inputs and exercise 2,000 randomized shader cases. Run them after changing the Plume layout enum or Vulkan masks.

## Exact tiled texture reach

When the guest has not committed all the padding around a texture, the renderer
needs the exact last byte touched before it can retry the read. For tiled levels
of at least 16 blocks, Blood checks at most 50 addresses. Smaller levels and
unsupported layouts use the original SDK scan. Linear levels keep the existing
constant-time calculation.

For coordinates below 8192, pitches from 1 through 8192 blocks and block sizes
of 1, 2, 4, 8 or 16 bytes, the SDK address fits in 30 bits. Advancing either
axis by 32 blocks increases the macro index and leaves all local selectors
unchanged. The final bit placement preserves the order of the offset when
these selectors are fixed. Thus only the last 32 coordinates on each axis
can contain a maximum. Each interval intersects at most five aligned groups
of eight. Within a group pair, the bank and high Y selector stay fixed.
The micro address increases with X and with Y of the same parity. Checking
the last X and the last Y of each available parity therefore covers the maximum
even at a clipped edge. Rounding each address to its containing unit's end
preserves order.

Run the independent SDK comparisons and optional timing loop in the configured build.

```sh
cmake --build out/linux-arm64 --target larecomp_blood_reach_test larecomp_render_wait_rules_test
out/linux-arm64/src/gpu/larecomp_blood_reach_test --bench
out/linux-arm64/src/gpu/larecomp_render_wait_rules_test
```

The benchmark measures the reach calculation alone. Textures whose padded range
is readable never call it. The game option `--larecomp.mcla_gpu_texture_decode_selftest=true`
also compares 1,500 generated levels against the reference decoder at startup.
