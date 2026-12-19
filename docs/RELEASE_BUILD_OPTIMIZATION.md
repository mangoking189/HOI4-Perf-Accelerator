# Release build optimization

The MSVC Release configuration enables CMake interprocedural optimization (IPO),
which uses whole-program optimization / link-time code generation (LTCG) when the
active toolchain supports it. The setting is established before the SDK
subdirectories are added, so their Release targets can participate as well as
the HOI4 plugin and offline test executable.

This complements the existing per-translation-unit `/O2` build and lets the
compiler optimize across eligible statically linked code. It can improve
inlining, constant propagation, and removal of unused code, but the actual
runtime effect depends on the HOI4 build, workload, compiler, and CPU. No
specific speedup is guaranteed.

## Configure

Default Release build (LTCG enabled when supported):

```powershell
cmake -S . -B build -A x64 -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -- /m
```

Disable LTCG when troubleshooting toolchain or link issues:

```powershell
cmake -S . -B build -A x64 -DCMAKE_BUILD_TYPE=Release -DPDX_LTCG_MODE=OFF
```

The existing `PDX_PGO_MODE=GEN|USE` flow takes precedence and is not changed
by the default LTCG option. PGO remains opt-in; it requires a representative
training profile and is not enabled automatically.

The optimization keeps the project's baseline x86-64 ISA and precise
floating-point settings. It does not enable AVX2 globally, relax floating-point
semantics, patch game data, or alter save/network formats.
