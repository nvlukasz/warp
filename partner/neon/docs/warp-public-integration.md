# Public Warp integration

Neon uses Warp's public external-source API, targeting Warp 1.20. The Python
package depends on `warp-lang` and does not bundle a separate Warp fork.

Neon owns grids, allocation, halo scheduling, streams, and kernel execution.
Warp registers native operations, compiles kernels, and exports CUDA artifacts.
The boundary is an exported CUDA entry point, not Warp's private executable hooks.

## Binding a module

```python
import neon
import warp as wp

wp.init()
neon.init()
neon.configure_warp_module(__name__)


@wp.kernel(enable_backward=False)
def coordinates(output: wp.array[wp.int32]):
    point = neon.ops.neon_idx_3d(1, 2, 3)
    output[0] = neon.ops.neon_get_x(point)
```

`neon.ops` is an ordinary Python module holding registered functions. Operations
are isolated from Warp's own namespace and from other addons. C++ bindings live
in `neon_warp`; the short Python and C++ names do not define registry ownership.

`configure_warp_module()` composes the participating module's build options with
Neon's include paths, preamble, explicit header dependencies, and virtual NVRTC
headers. It is idempotent. Importing Neon does not change global compiler flags
or clear the Warp cache. Containers configure their generated modules themselves.

The compatibility header subset in `neon/_nvrtc_headers` derives from NVIDIA
Jitify under its BSD license. It supports the declarations used by Neon's device
headers. It does not make arbitrary host standard-library operations callable
from a GPU. Unsupported host-only includes are guarded in Neon's headers.

## Values and lifetime

Native values remain subject to Warp's standard-layout and trivially-copyable
ABI checks. Integer vector copy operations are defaulted member copies. Dense
and block spans/partitions consequently satisfy the transport contract.
Multiresolution partitions have an explicit flat `Transport` descriptor; native
inheritance layout never crosses the boundary. Export and reconstruction copy
fields individually. Device operations reconstruct a local native view and
access its borrowed pointers.

Captured descriptors use the explicit byte-snapshot initializer. Capturing a
value freezes its descriptor bytes for compilation, including pointer addresses;
it does not snapshot array contents. A different descriptor must produce a new
kernel. Native operations receive descriptors as const references and may update
the allocation they point to. Scalar output parameters use `wp.ref[...]`. Dense and block write wrappers
make a trivial local descriptor copy before invoking native mutable accessors.

`neon.Int32Counter(array, device=...)` is a small explicit interop view used by
numerical verification kernels. It accepts one contiguous int32 element on the
declared CUDA device, retains the Warp allocation, and exposes an atomic
increment operation. Ordinary Warp arrays are passed as kernel arguments;
there is no implicit captured-array extension to Warp.

Descriptors returned by fields and grids retain their Python owner. Containers
also retain their loading closures, field tokens, and backend. `Container.close()`
synchronizes the backend before releasing these owners. Direct Warp users must
keep their kernel and descriptor owners alive until queued work completes and
use the device for which the descriptor was obtained. Explicitly freeing or
resizing an allocation invalidates descriptors that refer to it.

## Execution boundary

Container kernels use `entry_point_abi="external"` and a unique explicit name.
Their zero-argument entry points read captured POD descriptors and CUDA's native
thread/block identifiers through Neon span operations. They do not use `wp.tid()`
or a Warp launch-bounds argument.

Warp's public `compile_aot_module()` exports the artifact. Neon's native CUDA
loader uses the device primary context shared by Neon allocations and streams,
loads the module, and looks up the explicit entry-point name. Neon schedules its
normal physical three-dimensional launch. The backend retains loaded modules and
synchronizes before unloading them and releasing its context reference. Launches
restore the calling worker's CUDA context. Destructor cleanup makes a best-effort
attempt to synchronize and unload; explicit container close reports failures and
keeps owners alive if synchronization or native deletion fails.

These artifacts contain process-local captured pointers and are not portable
standalone application binaries. Neon keeps exported files private to the
container and does not advertise them for cross-process reuse.

## Building and validation

Build the Neon native library from this revision; older binaries use a different
multiresolution export contract. Configure a separate build directory:

```sh
cmake -S . -B build-public -DBUILD_NEON_SHARED_LIBS=ON -DBUILD_NEON_TESTING=OFF
cmake --build build-public --target libNeonPy neon_warp_transport_test -j 8
build-public/bin/neon_warp_transport_test
```

Install released Warp 1.20 or later independently. Before release, use the
assembled Warp integration checkout on `PYTHONPATH`; its `1.20.0.dev0` version
does not satisfy the final `warp-lang>=1.20.0` package requirement. For source
validation, install runtime dependencies such as NumPy and NVTX separately and
set `NEON_LIB_PATH` to this build's `libNeonPy` directory. Include the other Neon
library directories in the loader search path when running from a build tree.

The wheel contains Neon's six shared libraries and native headers. It installs
only the `NeonPython` CMake component, excluding FetchContent dependency install
targets. Native libraries find siblings through their `$ORIGIN` runtime search
path; an installed wheel does not require `NEON_LIB_PATH` or a source checkout.
Warp is supplied by its own wheel. For development-wheel validation, install the
assembled Warp wheel, NumPy, and NVTX into an isolated environment first, then
install the Neon wheel with `--no-deps` because its final-release dependency does
not accept Warp's development version. Use normal dependency resolution with
released Warp versions.

Run the Python unittest suite with this checkout's `py` directory on
`PYTHONPATH`. Use a dedicated `WARP_CACHE_PATH`, then rerun with the same cache to
exercise reuse. The native regression checks layout traits and a numerical
multiresolution descriptor round trip without allocating GPU memory. Python
checks cover basic values, closures, dense/block/multires containers, skeletons,
FP16, independent allocations, and asynchronous owner retention.

Neon's current Python runtime still requires CUDA. Generic Warp external-source
support on CPU-only machines is a separate guarantee. Single-GPU validation does
not establish multi-GPU scheduling correctness.

## Validation of this migration

On Linux x86_64, Python 3.12, CUDA Toolkit 13.0, and one RTX 5090, the full
28-test suite passed together in one process and again without clearing the
cache. This includes all 23 original tests and five additional public-contract
tests. The FP16 verifier also deliberately checks an incorrect expected value
and confirms the native atomic error counter reports a failure. The standalone
native transport test passed after a fresh build of this Neon revision.

The ABI checks found and fixed an existing Python block-index mismatch: native
indices contain an int8 coordinate triple and uint32 block ID (8 bytes), not a
12-byte int32 coordinate triple. Numerical tests exercise several coordinates
and block IDs including 4294967294. Explicit container cleanup exposed and fixed
a native multiresolution deletion bug that dereferenced the handle incorrectly.

The installed-wheel gate also passed all 28 tests from a directory outside both
source checkouts, using a fresh environment containing separate Neon and Warp
wheels. Both imports and Neon's native library resolved from `site-packages`.
`PYTHONPATH`, `NEON_LIB_PATH`, `NEON_USE_SOURCE_PY`, and `LD_LIBRARY_PATH` were unset;
compilation used the installed native and virtual headers. The same suite passed
again using its existing kernel cache. This local wheel targeted `sm_120`; this
check does not validate the full distribution architecture matrix.
