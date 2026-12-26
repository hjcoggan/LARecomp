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
