# Neon/XLB external-source preview

This branch contains the Warp external-source stack (MR3–9 on `90dc0e676`, which includes MR1 and MR2) and the matching Neon consumer under `partner/neon`. Clone this branch to get the native headers, Python bindings, Neon runtime source, and consumer tests together. CMake fetches Neon's normal upstream build dependencies.

The Neon source comes from the migrated revision `d9b749122420b23c27420392b39f80aa728e84cf`, based on Autodesk/Neon `v0.5.2a3`. The preview includes Neon's license and keeps the original source layout. The old Warp submodule and unrelated gallery media are omitted.

## Build and run on Linux

Use a CUDA-capable machine with a compatible toolkit, driver, C++ compiler with OpenMP, CMake and `uv`. Set `CUDA_HOME` and add the toolkit's `bin` directory to `PATH` before building. Run from the Warp checkout root. If CMake needs an explicit GPU architecture, add `-DCMAKE_CUDA_ARCHITECTURES=<architecture>` to the configure command.

```bash
preview_root="$PWD"
uv venv .venv
source .venv/bin/activate
uv pip install numpy nvtx
python build_lib.py

neon_build="$preview_root/.cache/neon-preview/build"
cmake -S partner/neon -B "$neon_build" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_NEON_SHARED_LIBS=ON -DBUILD_NEON_TESTING=OFF
cmake --build "$neon_build" --target libNeonPy neon_warp_transport_test -j 8

export PYTHONPATH="$preview_root/partner/neon/py:$preview_root"
export NEON_USE_SOURCE_PY=1
export NEON_LIB_PATH="$neon_build/libNeonPy"
export LD_LIBRARY_PATH="$NEON_LIB_PATH:$neon_build/libNeonCore:$neon_build/libNeonSys:$neon_build/libNeonSet:$neon_build/libNeonDomain:$neon_build/libNeonSkeleton:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export WARP_CACHE_PATH="$preview_root/.cache/neon-preview/warp"
export CUDA_CACHE_PATH="$preview_root/.cache/neon-preview/cuda"
mkdir -p "$WARP_CACHE_PATH" "$CUDA_CACHE_PATH"

"$neon_build/bin/neon_warp_transport_test"
python -m unittest discover -v -s partner/neon/py/tests -p 'test_*.py'
```

Rerun the unittest command with the same cache paths to exercise a warm cache. For just the first binding example, change the test pattern to `test_00_index3d.py`. For the first Neon-owned kernel launch, use `test_05_container.py`.

## Follow the code

- The [integration guide](neon/docs/warp-public-integration.md) explains the interface and ownership of native data.
- The [Python adapter](neon/py/neon/warp_api.py) registers types and functions and supplies module build options.
- The dense partition's [native header](neon/py/neon/dense/dPartition.h) and [Python bindings](neon/py/neon/dense/dPartition.py) show the two sides of a field operation.
- The [container](neon/py/neon/container.py) shows how Neon compiles a Warp kernel and launches the exported CUDA entry point.
- The [integration tests](neon/py/tests/test_public_warp_integration.py) cover descriptor lifetime, captures, and repeatable registration.

The bundled Python suite contains Lukasz's 23 original Neon cases and five additional migration regressions. All 28 pass on one RTX 5090 with cold and warm caches.

XLB callers that use `wp.neon_*` need to import Neon and call the corresponding `neon.ops.neon_*` handles. A dense D3Q19 equilibrium step passed on one GPU after this migration in a local checkout of `massimim/XLB@13322f811`. XLB multi-resolution applications and multi-GPU Neon remain unverified.
