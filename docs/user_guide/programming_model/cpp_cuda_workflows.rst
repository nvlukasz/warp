C++ and CUDA Workflows
======================

.. currentmodule:: warp

Warp is primarily authored from Python, but several workflows expose generated
C++/CUDA code or replay captured Warp work from a native host application. This
page collects the public entry points for those non-Python integration paths and
links to the detailed workflow documentation and examples.

Use this page when you need to:

- insert native C++/CUDA snippets into generated Warp kernels.
- ahead-of-time compile Warp kernels into source, PTX, or CUBIN files.
- load generated Warp binaries or source from a CUDA C++ application.
- serialize captured Warp work and replay it from C++ without a Python runtime.

.. _native_functions:

Native Snippets in Warp Kernels
-------------------------------

Use :func:`@wp.func_native <warp.func_native>` to insert native C++/CUDA code
into generated Warp modules. Native functions are useful when Warp does not
provide a built-in operation, CUDA intrinsic, synchronization pattern, or
low-level expression that your kernel needs.

Pure C++ snippets, meaning snippets without CUDA-only constructs, can be used
by CPU kernels. The same snippet can also be used by CUDA kernels if the code is
valid device code. CUDA-specific constructs, such as ``__shared__`` memory,
``__syncthreads()``, and CUDA atomics, require CUDA kernels.

The decorator takes native source code as a string. The decorated Python
function is a typed stub: its arguments define the names and types available to
the snippet, and its body should be ``...`` because Warp replaces the body with
the native snippet during code generation.

The thread index should be computed by the caller and passed explicitly. Native
snippets are inserted into generated C++/CUDA, so they cannot call
:func:`wp.tid() <warp.tid>` directly.

.. code-block:: python

    import numpy as np
    import warp as wp

    snippet = "out[tid] = x[tid] + 1.0f;"


    @wp.func_native(snippet)
    def increment(x: wp.array[wp.float32], out: wp.array[wp.float32], tid: int):
        ...


    @wp.kernel
    def increment_kernel(x: wp.array[wp.float32], out: wp.array[wp.float32]):
        tid = wp.tid()
        increment(x, out, tid)


    device = "cpu"
    x = wp.array(np.arange(4, dtype=np.float32), dtype=wp.float32, device=device)
    out = wp.zeros_like(x)
    wp.launch(increment_kernel, dim=x.shape, inputs=[x], outputs=[out], device=device)

CUDA Shared Memory
~~~~~~~~~~~~~~~~~~

Native snippets can use CUDA features that Warp does not expose directly. The
following example performs a reduction within a single 128-thread block using
shared memory. It assumes the launch uses exactly one block. Generalizing this
pattern to multiple blocks requires using a per-block thread index and storing
one result per block.

.. code-block:: python

    import numpy as np
    import warp as wp

    snippet = """
        __shared__ int sum[128];

        sum[tid] = arr[tid];
        __syncthreads();

        for (int stride = 64; stride > 0; stride >>= 1) {
            if (tid < stride) {
                sum[tid] += sum[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out[0] = sum[0];
        }
        """


    @wp.func_native(snippet)
    def reduce(arr: wp.array[int], out: wp.array[int], tid: int):
        ...


    @wp.kernel
    def reduce_kernel(arr: wp.array[int], out: wp.array[int]):
        tid = wp.tid()
        reduce(arr, out, tid)


    arr = wp.array(np.arange(128, dtype=np.int32), dtype=wp.int32, device="cuda")
    out = wp.zeros(1, dtype=wp.int32, device="cuda")
    wp.launch(reduce_kernel, dim=128, inputs=[arr], outputs=[out], block_dim=128, device="cuda")

.. _thread-block-clusters:

Thread Block Clusters and Distributed Shared Memory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`CUDA Thread Block Clusters
<https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html#thread-block-clusters>`_
group adjacent CTAs into a cluster whose blocks the hardware guarantees to
co-schedule on a single GPU Processing Cluster (GPC) — a hardware group of SMs
linked by an on-chip interconnect. That SM-to-SM path unlocks *distributed shared
memory*: each block can address the shared memory of every other block in its
cluster. Clusters require compute capability 9.0 (Hopper) or higher.

Set the cluster size with the :ref:`cluster_dim <kernel-cluster-dim>` kernel
argument. Warp emits the kernel's ``__cluster_dims__`` attribute from that value,
but the cluster machinery itself — distributed shared memory, cluster barriers,
and cluster rank queries — is reachable only from native CUDA code, so a
``@wp.func_native`` snippet is how you use it.

The example below reduces an array with a single cluster of ``CLUSTER_DIM``
blocks. Each block sums its own slice into shared memory; after a cluster
barrier, block 0 reaches into every peer block's shared memory through the
``__cluster_map_shared_rank`` device builtin to form the cluster-wide total. A
second cluster barrier keeps every block alive until block 0 has finished
reading, because a block must not exit while its shared memory is still being
accessed.

.. testcode::
    :skipif: wp.get_cuda_device_count() == 0 or wp.get_device("cuda:0").arch < 90

    import numpy as np
    import warp as wp

    CLUSTER_DIM = 4
    BLOCK_DIM = 32

    snippet = r"""
        const unsigned int lane = threadIdx.x;

        // Each block reduces its slice into a single shared-memory accumulator.
        __shared__ int s_partial;
        if (lane == 0) s_partial = 0;
        __syncthreads();
        atomicAdd(&s_partial, value);
        __syncthreads();

        // Cluster barrier: every block's s_partial is finalized and visible
        // across the cluster's distributed shared memory.
        asm volatile("barrier.cluster.arrive;" ::: "memory");
        asm volatile("barrier.cluster.wait;" ::: "memory");

        unsigned int rank, num_blocks;
        asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
        asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(num_blocks));

        // Block 0 gathers every peer's partial sum via distributed shared memory.
        if (rank == 0 && lane == 0) {
            int total = 0;
            for (unsigned int r = 0; r < num_blocks; ++r) {
                int *remote = (int *)__cluster_map_shared_rank(&s_partial, r);
                total += *remote;
            }
            out[0] = total;
        }

        // Second barrier: no block exits (freeing its shared memory) until
        // block 0 has finished reading every peer's accumulator.
        asm volatile("barrier.cluster.arrive;" ::: "memory");
        asm volatile("barrier.cluster.wait;" ::: "memory");
        """


    @wp.func_native(snippet)
    def cluster_reduce(value: int, out: wp.array[int]):
        ...


    @wp.kernel(cluster_dim=CLUSTER_DIM, enable_backward=False)
    def cluster_reduce_kernel(values: wp.array[int], out: wp.array[int]):
        tid = wp.tid()
        cluster_reduce(values[tid], out)


    # One cluster of CLUSTER_DIM blocks: launch exactly CLUSTER_DIM * BLOCK_DIM threads.
    n = CLUSTER_DIM * BLOCK_DIM
    values = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device="cuda")
    out = wp.zeros(1, dtype=wp.int32, device="cuda")
    wp.launch(
        cluster_reduce_kernel,
        dim=n,
        inputs=[values],
        outputs=[out],
        block_dim=BLOCK_DIM,
        device="cuda",
    )

    print(int(out.numpy()[0]))

.. testoutput::
    :skipif: wp.get_cuda_device_count() == 0 or wp.get_device("cuda:0").arch < 90

    8128

The ``"memory"`` clobber on each barrier stops the compiler from reordering
shared memory accesses across it. ``cluster_dim`` values 2–8 are portable across
all cluster-capable devices; values 9–16 are non-portable and depend on the GPU,
so query :func:`warp.get_cuda_max_cluster_dim` before using them.

Inline PTX
~~~~~~~~~~

Native snippets can also use `inline Parallel Thread Execution (PTX) assembly
<https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html>`_ inside CUDA
code. Inline PTX is useful when you need a GPU instruction that is not exposed
directly through Warp or CUDA C++.

The following example computes the sum of four byte-wise absolute differences
between two packed 8-bit values. The `PTX vabsdiff4 instruction
<https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#simd-video-instructions-vadd4-vsub4-vavrg4-vabsdiff4-vmin4-vmax4>`_
performs four byte-wise absolute differences and, with the ``.add`` modifier,
accumulates them into one 32-bit result.

.. testcode::
    :skipif: wp.get_cuda_device_count() == 0

    import numpy as np
    import warp as wp

    snippet = r"""
        unsigned int result;
        unsigned int zero = 0;
        asm("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;"
            : "=r"(result)
            : "r"(a), "r"(b), "r"(zero));
        return result;
        """


    @wp.func_native(snippet)
    def absdiff4_sum_u8(a: wp.uint32, b: wp.uint32) -> wp.uint32:
        ...


    @wp.kernel
    def absdiff4_kernel(
        a: wp.array[wp.uint32],
        b: wp.array[wp.uint32],
        out: wp.array[wp.uint32],
    ):
        tid = wp.tid()
        out[tid] = absdiff4_sum_u8(a[tid], b[tid])


    def pack4(values):
        return np.uint32(values[0] | (values[1] << 8) | (values[2] << 16) | (values[3] << 24))


    a_host = np.array([pack4([10, 20, 30, 40]), pack4([0, 128, 255, 13])], dtype=np.uint32)
    b_host = np.array([pack4([13, 18, 41, 35]), pack4([255, 120, 0, 15])], dtype=np.uint32)

    a = wp.array(a_host, dtype=wp.uint32, device="cuda")
    b = wp.array(b_host, dtype=wp.uint32, device="cuda")
    out = wp.zeros_like(a)
    wp.launch(absdiff4_kernel, dim=a.shape, inputs=[a, b], outputs=[out], device="cuda")

    # [3 + 2 + 11 + 5, 255 + 8 + 255 + 2]
    print(out.numpy().tolist())
    np.testing.assert_array_equal(out.numpy(), np.array([21, 520], dtype=np.uint32))

.. testoutput::
    :skipif: wp.get_cuda_device_count() == 0

    [21, 520]

The ``"r"`` constraints bind the operands to 32-bit integer registers, which
matches the ``.u32`` instruction operands. The final PTX operand is an
accumulator and is supplied as a zero-initialized register in this example. If
the assembly reads or writes memory through pointers, add the appropriate
``"memory"`` clobber as described in NVIDIA's inline PTX documentation.

Returning Values
~~~~~~~~~~~~~~~~

A native snippet can return a value when the Python stub declares a return type.
Warp supports scalar, vector, matrix, quaternion, array, and fixed-array return
types. Struct return values are not supported.

.. code-block:: python

    snippet = """
        float sq = x * x;
        return sq;
        """


    @wp.func_native(snippet)
    def square(x: wp.float32) -> wp.float32:
        ...

Pass-by-reference Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Native functions can use :class:`wp.ref[T] <warp.ref>` parameters for scalar,
vector, matrix, quaternion, or struct values that should be mutated in place.
Inside the native snippet, a ``wp.ref[T]`` parameter is visible as a C++/CUDA
reference named after the Python parameter:

.. code-block:: python

    @wp.func_native("x = x + 5;")
    def add_five(x: wp.ref[wp.int32]):
        ...


    @wp.kernel(enable_backward=False)
    def add_five_kernel(values: wp.array[wp.int32]):
        i = wp.tid()
        add_five(values[i])

Call sites must pass an addressable expression, such as a local variable,
function parameter, array element, struct field, vector or matrix component, or
nested field rooted at an array element. If the native function is used in a
tape-recorded computation, provide an ``adj_snippet``; adjoint variables for
``wp.ref`` parameters use the same ``adj_`` prefix and are also snippet-visible
as references.

Use :func:`wp.address_of(expr) <warp.address_of>` when a native snippet needs a
raw pointer to a specific addressable expression instead of a ``wp.ref[T]``
parameter. Use ``array.ptr`` for the base pointer of an entire array, and use
``wp.address_of(expr)`` for local variables, array elements, components, or
nested fields such as ``wp.address_of(v.y)`` and
``wp.address_of(outers[i].inner.value)``:

.. code-block:: python

    @wp.func_native("*(float*)ptr += delta;")
    def add_to_ptr(ptr: wp.uint64, delta: wp.float32):
        ...


    @wp.kernel(enable_backward=False)
    def add_to_ptr_kernel(values: wp.array[wp.float32]):
        i = wp.tid()
        local = wp.float32(1.0)
        add_to_ptr(wp.address_of(local), wp.float32(2.0))
        add_to_ptr(wp.address_of(values[i]), local)

Raw pointer writes performed through native snippets are not automatically
differentiable by Warp. Keep those kernels forward-only or provide the
appropriate manual adjoint for the surrounding native operation.

Differentiable Native Functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a native function participates in a tape-recorded computation, provide an
``adj_snippet`` that accumulates adjoints for the native operation. Adjoint
variables use the ``adj_`` prefix, and return-value adjoints are named
``adj_ret``.

.. code-block:: python

    snippet = "out[tid] = 2.0f * x[tid] + y[tid];"
    adj_snippet = """
        adj_x[tid] += 2.0f * adj_out[tid];
        adj_y[tid] += adj_out[tid];
        """


    @wp.func_native(snippet=snippet, adj_snippet=adj_snippet)
    def axpy(
        x: wp.array[wp.float32],
        y: wp.array[wp.float32],
        out: wp.array[wp.float32],
        tid: int,
    ):
        ...

During the backward pass, Warp runs a forward replay phase. By default, native
functions replay the original ``snippet``. If the forward snippet has side
effects that should not be repeated, such as mutating a counter with an atomic
operation, provide ``replay_snippet``. An empty string is a valid no-op replay
snippet.

.. code-block:: python

    snippet = """
        int next_index = atomicAdd(counter, 1);
        thread_values[tid] = next_index;
        """
    replay_snippet = ""


    @wp.func_native(snippet, replay_snippet=replay_snippet)
    def record_index(counter: wp.array[int], thread_values: wp.array[int], tid: int):
        ...

Native Function Limitations
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Native snippets are inserted into generated C++/CUDA and are not parsed as
  Warp code.
- The snippet can refer to variables named after the typed Python stub
  arguments.
- CUDA-specific snippets cannot run on CPU devices.
- Type hints must accurately describe the stub arguments and return type.
- Struct return values are unsupported.
- Users are responsible for native-code correctness, synchronization, memory
  safety, and portability.

External Build Inputs
---------------------

.. admonition:: Experimental

    The external-compilation APIs described in this section are experimental
    and may change without deprecation in future releases. The registration
    functions live in :mod:`warp.experimental.build`, which must be imported
    explicitly.

Extra build inputs for a module can be grouped in
:class:`wp.ModuleBuildOptions <warp.ModuleBuildOptions>`:

.. code:: python

    build_options = wp.ModuleBuildOptions(
        include_dirs=[my_include_dir],
        headers=["external_framework/operations.h"],
        extra_build_dependencies=[my_operations_header],
    )
    wp.set_module_options({"extra_build_options": build_options})

``include_dirs`` and ``headers`` apply to both CPU and CUDA modules. Warp
turns each header name into a quoted ``#include`` directive; the adapter does
not need to construct a preamble for ordinary includes. Names are relative,
slash-separated paths without empty, ``.`` or ``..`` components. Put absolute
directory paths in ``include_dirs`` instead.

For headers that need configuration macros or backend-specific declarations:

.. code:: python

    build_options = wp.ModuleBuildOptions(
        include_dirs=[my_include_dir],
        headers=["external_framework/common.h"],
        cpu_headers=["external_framework/cpu.h"],
        cuda_headers=["external_framework/cuda.h"],
        preamble="#define EXTERNAL_FRAMEWORK_WARP 1",
    )

Warp emits the common ``preamble``, the corresponding
``extra_cpu_preamble`` or ``extra_cuda_preamble``, the common ``headers``,
and finally the corresponding backend's header list, in that order. The
existing backend-specific include directories are searched after the common
directories. Manual preambles can still contain arbitrary includes and native
code when the convenience lists are insufficient.

The preambles and generated includes are inserted after Warp's own headers,
but before codegen-only cast macros and the generated code. An external header may therefore use public
Warp macros such as ``CUDA_CALLABLE`` and ordinary C++ function-style casts,
and the generated kernels see everything the preamble declares. A preamble
cannot define macros that Warp's headers consume, because those are already
included.

Warp hashes the configured include-directory paths, header names and their
order, but not the contents of physical headers resolved through them. List external headers and other build inputs in
``extra_build_dependencies`` so Warp also hashes their contents. Dependency
contents are re-read whenever the module hash is recomputed — after
``wp.set_module_options()`` or in a new process — not on every launch.

Changes to a :class:`wp.ModuleBuildOptions <warp.ModuleBuildOptions>` instance
take effect when it is passed to :func:`wp.set_module_options()
<warp.set_module_options>`. After modifying an instance, call
``wp.set_module_options()`` again so Warp invalidates the module's cached
compilation state.

Addons should apply their options with :func:`warp.set_module_build_options`.
Use the addon's Python module name as its key. Repeating the call replaces that
addon's contribution in its original position, preserving inputs from other
addons and refreshing declared file dependencies. With the default
``strip_hash=False``, changed inputs select a new content-hashed artifact and
unchanged inputs reuse the cached binary:

.. code:: python

    wp.set_module_build_options(addon_build_options, key=__name__, module=kernel.module)

The function snapshots the supplied options. After changing an options instance
or a declared header file, call it again to update the module. The key is local
to the configured module; it does not create a global addon registration.
Setting ``extra_build_options`` directly with ``wp.set_module_options()`` replaces
all build inputs, including named addon contributions.

``strip_hash=True`` disables automatic artifact refresh. Reapplying build options
can update dependency hashes while still reusing loaded code or existing artifact
files. For each AOT rebuild that needs stable symbol names, pass a fresh
``module_dir`` to :func:`warp.compile_aot_module` and load the resulting artifact
into a new external runtime module. Unloading a module alone does not remove an
existing stripped artifact from disk.

For explicit composition, ``first.merged(second)`` returns an independent copy
with each option set's complete preamble and include block in argument order.
The result's public fields still describe the first set; for example, replacing
``result.headers`` replaces the first set's headers. Appended sets remain snapshots
of their inputs. ``merged()`` appends every supplied set, so use
``set_module_build_options()`` for repeated addon configuration. Both operations
preserve intentional repeated includes within an option set.

Dependency Forms and Addon Ownership
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The supported dependency forms are:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Dependency
     - Declaration
     - Ownership
   * - Definitions in CPU/CUDA headers
     - Include directories, preambles, and ``extra_build_dependencies``
     - Warp compiles the visible definitions into its kernel module.
   * - Virtual CUDA headers
     - ``extra_cuda_headers``
     - Warp supplies the explicit, module-scoped sources to NVRTC.
   * - A host runtime loaded by the addon
     - The addon's loader, for example ``ctypes.CDLL``
     - The addon deploys and retains the library, creates resources, and passes
       supported descriptors or arrays to Warp.

Loading a host shared library does **not** make its symbols callable from Warp
kernels. ``extra_build_dependencies`` describes content identity, not a linker
input. There is currently no public external link-input API for CPU objects,
archives, or shared-library symbols used inside kernels, or for CUDA PTX, CUBIN,
fatbin, or LTO-IR inputs. Provide header-visible device/CPU implementations for
registered operations. Warp's private MathDx linking path is not a supported
external-library interface.

The Neon integration uses header-visible device operations and an addon-managed
host runtime. This does not require linking Neon's host shared library into a
Warp-generated kernel. Other frameworks that require separately compiled kernel
symbols need an explicit linking feature with defined input formats and ABI
requirements; listing their files as build dependencies is insufficient.

Keep each addon's build requirements together and compose them with ``merged()``.
The order of include directories and preambles is preserved; the first matching
include directory wins. Use distinct header paths and C++ namespaces across
addons, and include guards for headers that may be reached more than once.
List **every direct and transitive header** whose edits should invalidate the
module. Warp does not scan arbitrary dependency trees. Declared dependency bytes
also invalidate NVRTC precompiled headers, even if a file retains its path, size,
and modification timestamp. A missing declared dependency raises ``ValueError``
before compilation.

An addon should load its host runtime and its required libraries before creating
resources or invoking the registered operations. Use the platform loader's normal
search-path and dependency ordering, publish an ABI compatible with the packaged
headers, and report load failures or missing exports at the package boundary.
Keep library and resource owners alive until asynchronous work has completed.
Do not serialize process-local resource addresses as portable artifacts.

The self-contained
``warp/examples/interop/example_external_addon.py`` example registers a native
configuration value and a header-defined operation for CPU and CUDA. It lists a
transitive header dependency and composes its options with the consumer's existing
configuration. Run it directly with ``--device cpu`` or ``--device cuda:0``.
Optionally build its small host runtime on Linux:

.. code:: bash

    c++ -shared -fPIC warp/examples/interop/external_addon/runtime.cpp -o /tmp/libexample_addon.so
    python -m warp.examples.interop.example_external_addon --host-library /tmp/libexample_addon.so

The host runtime supplies configuration through a C ABI. The example keeps its
``ctypes.CDLL`` owner alive through synchronization and reports missing files,
loader errors, and missing exported functions separately. Without the optional
runtime, the same header-defined operations work without an external compiler or
shared library.

Virtual CUDA Headers
~~~~~~~~~~~~~~~~~~~~

An addon can supply in-memory headers to NVRTC without changing the compiler
configuration of other modules:

.. code:: python

    addon_options = wp.ModuleBuildOptions(
        extra_cuda_headers={
            "my_addon/config.h": "#define ADDON_SCALE 2\n",
            "my_addon/operations.h": (
                '#include "my_addon/config.h"\n'
                "CUDA_CALLABLE int addon_scale(int x) { return x * ADDON_SCALE; }\n"
            ),
        },
        cuda_headers=["my_addon/operations.h"],
    )
    wp.set_module_options({"extra_build_options": addon_options}, module=kernel.module)

``cuda_headers`` is a list of names to include; ``extra_cuda_headers`` is a
mapping that supplies the source contents for virtual headers. Supplying a
virtual source does not include it automatically. NVRTC searches these virtual
names before the configured include directories.
Names are relative, slash-separated include paths; absolute paths, empty path
components, ``.`` and ``..`` components, and embedded NUL characters are rejected.
Virtual headers match the exact name in an include directive; mapping names do
not create directories for relative include lookup. For example, a virtual
``my_addon/operations.h`` must include its sibling as
``#include "my_addon/config.h"``, rather than ``#include "config.h"``.
Warp hashes both names and complete source strings, including headers reached
transitively, and includes that identity in NVRTC's precompiled-header matching.
Reapply the options after changing header contents. When composing options with
``merged()``, identical definitions are shared and conflicting definitions of
the same include name raise ``ValueError``.

This mechanism lets a framework provide an explicit compatibility facade for
mixed headers that mention unused host types. Warp does not replace standard
headers globally or provide a complete host standard library for device code.
An addon owns its compatibility declarations and their supported subset; it must
not substitute empty types for objects whose layout or behavior a kernel uses.
For device standard-library operations, prefer supported ``cuda::std`` facilities
from libcu++, adding the corresponding Toolkit/CCCL include directories explicitly.
NVRTC still rejects unsupported host-only code, including explicitly ``__host__``
functions, even when they are not called. Separate such declarations or guard them
for ``__CUDACC_RTC__`` in the framework's headers rather than changing their
execution-space annotations.

``extra_cuda_headers`` is CUDA-only and requires NVRTC. CPU modules use their
own include directories and preamble, so a CUDA compatibility facade cannot
replace a CPU header. AOT compilation and binary-only graph export work normally;
portable graph export with ``source_fallback=True`` rejects modules requiring
virtual headers because the capture format does not embed them.

CPU-Only External Packages
--------------------------

A portable addon can import, register native types and functions, configure
headers, and execute CPU kernels without a CUDA-capable GPU, driver, or toolkit.
Keep registration independent of device discovery. Use ``extra_cpu_preamble``
and ``extra_cpu_include_dirs`` for the CPU implementation; configure CUDA headers
separately through the corresponding CUDA options. Importing the package should
not initialize CUDA or load a CUDA-only host library.

The executable ``warp.examples.interop.example_external_addon`` demonstrates
one public operation implemented by separate CPU and CUDA headers. Its optional
host runtime is loaded through ctypes only when a library path is supplied;
it is owned by the addon and is not linked into generated kernels. Run it on a
CPU-only installation with:

.. code:: shell

    uv run -m warp.examples.interop.example_external_addon --device cpu

Warp supplies the CPU JIT compiler. Building Warp itself or an addon's host
library requires a host C++ compiler; headers using the platform's C++ standard
library also require its development headers and explicit include directories in
``extra_cpu_include_dirs``. The embedded CPU compiler does not automatically
discover the host compiler's C++ standard-library include search paths. A source
build can explicitly omit CUDA and MathDx:

.. code:: shell

    uv run build_lib.py --no-cuda --no-use-libmathdx

Native types retain the same standard-layout, trivially-copyable ABI requirements
on CPU. Package all required headers with the addon and list direct and transitive
headers in ``extra_build_dependencies``. The example's CUDA header rejects CPU
compilation with a message naming the CPU alternative. CUDA-only packages should
likewise reject unsupported devices explicitly instead of falling back to an
unrelated implementation or loading unused GPU libraries at import time.

CI runs ``tools/ci/test_cpu_external_addon.py`` in a plain Linux container with no
CUDA libraries, toolkit, or GPU devices. It builds a CPU-only Warp wheel, installs
it into a separate environment, and validates the packaged addon with and without
its compiled host runtime. This checks packaging and the entire CPU workflow,
beyond selecting ``device="cpu"`` on a CUDA-equipped development machine.

External Native Value Types
---------------------------

External C++ value types can be used directly as kernel annotations, built-in
arguments and return values, Warp struct fields, and array dtypes. Define the
host ABI with :class:`ctypes.Structure` and register the same class:

.. code:: python

    import ctypes
    import warp as wp
    import warp.experimental.build

    class Color(ctypes.Structure):
        _fields_ = [
            ("r", ctypes.c_float),
            ("g", ctypes.c_float),
            ("b", ctypes.c_float),
        ]

    wp.experimental.build.add_native_type(
        Color,
        native_name="render::Color",
        fields="auto",
        initializer="aggregate",
    )

Two adapters may register different ctypes classes for the same C++ type. Their
native name, layout, exposed field types, and initialization policy must agree.
Equivalent registrations are interchangeable in Warp calls, native arrays, and
Warp struct fields, including nested native values. Conflicting registrations
fail immediately. Python ctypes constructors retain their own class rules; use
the appropriate ctypes class when constructing nested values in Python.

``fields="auto"`` reuses the ctypes declarations in their original order. It
supports ``c_bool``, signed and unsigned integer types, ``c_float``, ``c_double``,
and nested types already registered with ``add_native_type()``. Platform aliases
such as ``c_int`` and ``c_long`` follow their ctypes widths. ``c_uint16`` is an
unsigned integer; explicitly map it to ``wp.float16`` or ``wp.bfloat16`` only when
the C++ field has that floating-point type.

Use an explicit field mapping when the ABI needs a different supported Warp
representation or only some fields should be visible. Inference rejects pointers,
fixed-size arrays, and unregistered nested structures instead of guessing their
meaning. It also rejects inherited ctypes layouts; use a flat descriptor for those
layouts. Bit-fields are unsupported in every registration mode. Omitting ``fields``
continues to register an opaque type. Inferred and equivalent explicit mappings
have the same registration and compilation identity.

The exact C++ definition must be made visible using the module preamble and
include-directory options above. Warp emits compile-time checks for standard
layout, trivial copyability, size, and alignment. CPU and CUDA compilation
also check each exposed member's C++ type. CPU compilation checks every exposed
field offset, while CUDA compilation checks each field size. Setting
``initializer="aggregate"`` opts into ordered field construction such as
``Color(r, g, b)`` inside kernels. In this mode, ``fields`` must contain every
ctypes field in declaration order. Default and explicit copy construction are
available independently of the initialization policy. Native value transfers use
copy construction, so types with const members do not need a C++ copy assignment
operator. This applies to local copies, control-flow merges, function results,
and writes to arrays or aggregate fields. Explicit copies have independent value
storage; ``wp.ref`` arguments and array descriptors retain their alias semantics.
Native fields remain nondifferentiable, while floating-point fields alongside
them in Warp structs can carry gradients.

Pass ``fields=None`` (the default) for an opaque type. Opaque values can cross
kernel and registered built-in boundaries and can be stored in arrays, but
their members are not exposed and captured constants require explicit opt-in. Warp does not manage
resources referenced by opaque values; the external package remains
responsible for their ownership and lifetime.

An opaque, standard-layout and trivially copyable native type can explicitly opt
into captured byte snapshots with ``initializer="bytes"``. Warp reconstructs a
properly aligned, default-constructed object from the captured ctypes representation;
it does not invoke an external byte constructor or waive ABI checks. The snapshot is
an immutable compile-time value. Use ``NativeType(captured_value)`` inside a kernel
to make a mutable local copy. Ordinary native types also support explicit copy
construction.

A captured pointer is an address, not ownership of its allocation. The addon must
retain all referenced resources until asynchronous work completes and use them only
on an appropriate device. Pointee contents remain runtime data. Capture schema and
bytes participate in compilation identity; mutating a ctypes object after compilation
does not update an already compiled kernel. Create a new binding/kernel for a new
snapshot, or pass changing values as launch arguments. Address-bearing snapshots are
process-local and must not be reused as portable AOT artifacts. Graph serialization
rejects kernels containing captured byte snapshots, including snapshots nested in
structs or used by called functions, because opaque bytes cannot be safely relocated.
This conservative restriction also applies to byte snapshots that happen to contain
only values. Same-process graph capture/replay and AOT compilation remain available;
ordinary native values passed as kernel arguments are unaffected.

Native value types do not automatically gain arithmetic or differentiation.
Register operations explicitly with :func:`warp.experimental.build.add_builtin`,
and leave ``requires_grad`` disabled on Warp arrays containing native value types.

A native value can provide context to a Warp function. For example, this helper
uses a native ``Color`` without differentiating the color itself:

.. code:: python

    @wp.func
    def scale_with_context(color: Color, value: float):
        """Scale a differentiable value using a C++ Color."""
        return color.r * value

Warp computes the derivative with respect to ``value``; ``color.r`` has no
gradient. This also works with Warp arrays of ``Color`` values and native value
fields inside Warp structs. Ordinary floating-point fields in those Warp structs remain
differentiable.

Constructing Framework Objects from Descriptors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A framework object with a custom binary constructor, nontrivial destructor, or
other unsupported layout should stay in C++. Register a small, trivially copyable
transport descriptor and construct the framework object inside an ordinary native
wrapper. The native factory can perform the framework-specific initialization;
Warp only needs to understand the descriptor and the wrapper's result.

For example, ``external_framework.h`` can define:

.. code:: cpp

    namespace external_framework {
    struct FieldDescriptor { const float* data; float bias; };

    class Field {
        const float* data_;
        float bias_;
    public:
        CUDA_CALLABLE explicit Field(FieldDescriptor d) : data_(d.data), bias_(d.bias) {}
        CUDA_CALLABLE ~Field() {}  // A nontrivial object, used only inside C++.
        CUDA_CALLABLE float read(int i) const { return data_[i] + bias_; }
    };

    CUDA_CALLABLE inline Field make_field(FieldDescriptor d) { return Field(d); }
    CUDA_CALLABLE inline float read_field(FieldDescriptor d, int i) {
        auto field = make_field(d);
        return field.read(i);
    }
    }

The Python adapter registers the descriptor and wrapper. It exposes only ``bias``;
the pointer remains opaque. The ``Field`` class needs no Warp registration:

.. code:: python

    class FieldDescriptor(ctypes.Structure):
        _fields_ = [("data", ctypes.c_void_p), ("bias", ctypes.c_float)]

    wp.build_experimental.add_native_type(
        FieldDescriptor,
        native_name="external_framework::FieldDescriptor",
        fields={"bias": wp.float32},
        initializer="bytes",
    )
    read_field = wp.build_experimental.add_builtin(
        "read_field",
        {"descriptor": FieldDescriptor, "index": wp.int32},
        wp.float32,
        native_name="external_framework::read_field",
        scope=__name__,
    )

The user can capture a descriptor, make a mutable local copy, and call the wrapper:

.. code:: python

    data = wp.array([2.0, 5.0], dtype=wp.float32, device=device)
    descriptor = FieldDescriptor(data.ptr, 1.0)

    @wp.kernel(enable_backward=False)
    def sample(out: wp.array[wp.float32]):
        i = wp.tid()
        local = FieldDescriptor(descriptor)
        local.bias += 2.0
        out[i] = read_field(local, i)

    # Make external_framework.h visible using the module build options above.
    out = wp.empty(2, dtype=wp.float32, device=device)
    wp.launch(sample, dim=2, outputs=[out], device=device)
    # out.numpy() is [5.0, 8.0]; descriptor.bias is still 1.0.

Keep ``data`` alive until the launch completes. Each local descriptor has its own
``bias`` value but still refers to the same allocation. The native object is
constructed and destroyed within the wrapper invocation; this pattern does not
transport or persist that object's internal state between calls. The wrapper has
no derivative in this example, so the kernel explicitly disables backward code.

External Function Signatures
----------------------------

Use :func:`warp.experimental.build.add_builtin` to give an external C++ function
a Python name, ordered argument types, and a return type. Omit the return type
for C++ ``void``. The returned handle supports positional and keyword calls.

Use ``wp.ref[T]`` for a mutable C++ ``T&`` argument. Given this header declaration:

.. code:: cpp

    namespace my_addon {
    CUDA_CALLABLE inline void write(float& output, float value) {
        output = value;
    }
    }

Register it in Python:

.. code:: python

    write = wp.experimental.build.add_builtin(
        "my_addon_write",
        {"output": wp.ref[wp.float32], "value": wp.float32},
        native_name="my_addon::write",
    )

Inside a kernel, pass an array element or a mutable local:

.. code:: python

    write(output[i], value)
    local = float(0.0)
    write(local, value)

These calls update the original storage. If two reference arguments point to the
same element, they see each other's writes. A literal or temporary expression,
such as ``write(0.0, value)``, is rejected. Calls with mutable reference parameters require
``enable_backward=False`` unless protected by custom gradient and replay functions,
as shown below.

Overloads must differ in their ordered argument types. Changing only parameter
names, return types, or reference qualifiers cannot distinguish a call and is
rejected. Repeating an identical registration is allowed; changing an existing
registration's derivative settings is a conflict.

External Function Gradients
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Warp does not infer derivatives from C++ headers. Choose one of these approaches:

- Supply a C++ adjoint and register the operation with ``is_differentiable=True``.
  The example below uses a ``float`` input and return value.
- Wrap the operation in :func:`warp.func` and supply :func:`warp.func_grad`
  to write the derivative in Warp. This also lets you pass native value types
  while differentiating ordinary Warp arguments.

By default, external registrations are non-differentiable: no gradient flows
through the call. The call can still run during backward replay. If it changes
state, follow the replay guidance below.

Supply a C++ adjoint
^^^^^^^^^^^^^^^^^^^^^^

Save the following header as ``external_framework.h``. It supplies the forward
operation and its derivative:

.. code:: cpp

    #pragma once

    namespace external_framework {

    CUDA_CALLABLE inline float square(float x) {
        return x * x;
    }

    CUDA_CALLABLE inline void adj_square(float x, float& adj_x, float adj_result) {
        adj_x += 2.0f * x * adj_result;
    }

    }

Save this Python script as ``external_framework_example.py`` beside the header.
Start by registering the C++ operation. Warp finds its derivative by adding
``adj_`` to the function name in the same C++ namespace:

.. code:: python

    from pathlib import Path

    import warp as wp
    import warp.experimental.build

    square = wp.experimental.build.add_builtin(
        "external_framework_square",
        input_types={"x": wp.float32},
        value_type=wp.float32,
        native_name="external_framework::square",
        is_differentiable=True,
    )

Call it from a kernel:

.. code:: python

    @wp.kernel
    def compute_loss(x: wp.array[wp.float32], loss: wp.array[wp.float32]):
        """Compute a scalar loss with the external square operation."""
        loss[0] = square(x[0])

Include the header in this kernel's module:

.. code:: python

    header = Path(__file__).resolve().with_name("external_framework.h")
    build_options = wp.ModuleBuildOptions(
        extra_cpu_include_dirs=[str(header.parent)],
        extra_cuda_include_dirs=[str(header.parent)],
        extra_cpu_preamble='#include "external_framework.h"',
        extra_cuda_preamble='#include "external_framework.h"',
        extra_build_dependencies=[str(header)],
    )
    wp.set_module_options({"extra_build_options": build_options}, module=compute_loss.module)

Record a launch and run backward. Append each of these blocks to the same script:

.. code:: python

    device = "cpu"  # Use "cuda:0" to run on a GPU.
    x = wp.array([3.0], dtype=wp.float32, device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=wp.float32, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(compute_loss, dim=1, inputs=[x], outputs=[loss], device=device)

    tape.backward(loss=loss)

Run ``uv run python -i external_framework_example.py``, then inspect the forward
result and gradient in the same Python session:

.. code-block:: pycon

    >>> print(loss.numpy())
    [9.]
    >>> print(x.grad.numpy())
    [6.]

``tape.backward()`` calls ``external_framework::adj_square`` automatically. Its
arguments are the original inputs, references to their gradients, and the
return-value gradient (omitted for a ``void`` return). Use ``+=`` to accumulate
into input gradients. Here the loss gradient is one, giving ``dx = 2 * 3 = 6``.
``CUDA_CALLABLE`` makes the same header usable on CPU and CUDA.

Use the forward result in an adjoint
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Some C++ adjoints use the forward result. For example, the derivative of
``sqrt(x)`` is ``1 / (2 * result)``. Register such a function with both
``is_differentiable=True`` and ``adjoint_uses_forward_output=True``:

.. code:: cpp

    CUDA_CALLABLE inline float root(float x) {
        return wp::sqrt(x);
    }

    CUDA_CALLABLE inline void adj_root(float x, float result, float& adj_x, float adj_result) {
        adj_x += adj_result / (2.0f * result);
    }

.. code:: python

    root = wp.experimental.build.add_builtin(
        "external_framework_root",
        {"x": wp.float32},
        wp.float32,
        native_name="external_framework::root",
        is_differentiable=True,
        adjoint_uses_forward_output=True,
    )

Place these definitions in the same ``external_framework`` namespace as the
previous example. Warp recomputes ``root(x)`` during backward replay and passes
that result after the original inputs, before the gradient arguments. It does
not save the original forward result. The same rule applies to :func:`warp.grad`.
This option requires a differentiable registration with a non-void return.

Provide a Warp gradient and safe replay
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use :func:`warp.func_grad` to define a wrapper's derivative in Warp. The wrapper
can accept native value types, such as ``Color``, and differentiate ordinary Warp
arguments, such as ``float``. The native value itself has no gradient.

For a wrapper that calls an external reference operation, also provide
:func:`warp.func_replay`. Backward execution may need to recompute forward values;
repeating the original mutation could change data twice.

Using ``write`` from above, define the forward operation, its derivative, and a
replay that recomputes the result without the reference write:

.. code:: python

    @wp.func
    def square_with_native_write(x: float):
        """Square a value through an external reference write."""
        result = float(0.0)
        write(result, x * x)
        return result

    @wp.func_grad(square_with_native_write)
    def square_grad(x: float, adj_ret: float):
        """Accumulate the square gradient."""
        wp.adjoint[x] += 2.0 * x * adj_ret

    @wp.func_replay(square_with_native_write)
    def square_replay(x: float):
        """Recompute the square without repeating the forward reference write."""
        return x * x

Put these callbacks on the function that contains the complete mutating
operation. A callback on an inner function does not protect the ordinary forward
body of an outer wrapper. A direct :func:`warp.grad` call uses the custom gradient
without replaying the original function.

Your wrapper must preserve any values needed to compute gradients and avoid
unintended writes during replay. Custom callbacks may call external operations,
but passing an array or a native value containing a pointer by value does not
make the referenced data immutable. Warp rejects unprotected ``wp.ref`` replay; it cannot detect
hidden writes through a C++ pointer.

Limits when differentiating native value types
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- Registered C++ adjoints support ordinary Warp types. Mutable reference inputs,
  native value inputs or outputs, and Warp arrays containing native values require
  a :func:`warp.func_grad` wrapper instead.
- A Warp function returning a native value can still propagate gradients through
  writes to ordinary Warp arrays. The native return value has no gradient.
- A function returning both native values and ordinary Warp values requires a
  custom :func:`warp.func_grad`. For :func:`warp.grad`, expose ordinary Warp
  outputs through a wrapper; native outputs cannot receive gradient seeds.
- A native snippet that takes or returns native value types needs an explicit
  C++ adjoint to participate in backward execution. This includes native values
  nested inside Warp structs or arrays, and snippets that return nothing but
  write to differentiable arrays. Use a no-op adjoint only when no derivative
  contribution is needed.

Explicit Native Methods
-----------------------

Use :func:`warp.build_experimental.add_method` to expose a native operation as
``value.method(...)`` in kernels. This is explicit syntax for a registered C++
free-function wrapper; Warp does not discover C++ methods or implement Python
inheritance, virtual dispatch, or operator overloads.
Equivalent ctypes adapters registered for the same native type share method dispatch,
including values returned by a canonical factory or exposed through nested fields.

.. code:: python

    scaled = wp.build_experimental.add_method(
        Color,
        "scaled",
        {"factor": wp.float32},
        Color,
        native_name="my_addon::scale_color",
    )

The wrapper receives the native value as its first argument, followed by the
registered arguments. Kernels can use either ``color.scaled(2.0)`` or the returned
function handle ``scaled(color, 2.0)``. Methods belong to the registered native
type; two addons' distinct types can expose the same method names. Methods cannot
shadow ctypes fields. In kernels, registered methods take precedence over
same-named host Python methods, properties, and static attributes, including on
captured native values. Host Python access is unchanged. Call methods on native
values; calling them on the native type is not supported. Register methods before
compiling consuming kernels; registration may follow their decoration. Adding a
native type, method, external function, or overload refreshes cached compilation
identities for consuming modules. Equivalent registrations preserve existing
cached variants.

By default, the receiver is passed by value. To modify the receiver's storage,
register with ``mutates_self=True`` and provide a wrapper whose first argument
is C++ ``Color&``:

.. code:: python

    wp.build_experimental.add_method(
        Color,
        "scale_in_place",
        {"factor": wp.float32},
        native_name="my_addon::scale_color_in_place",
        mutates_self=True,
    )

Then ``colors[i].scale_in_place(2.0)`` updates the array element. Assigning
``color = colors[i]`` first creates a local copy; mutating ``color`` changes that
copy. Mutating a captured constant or a temporary function result is rejected.
Passing a descriptor by value does not copy resources it points to; the addon
remains responsible for resource ownership and the wrapper's side effects.
Methods follow external-function overload rules and are non-differentiable.
Bound method objects are not supported as callable values; pass the returned
free-function handle with an explicit receiver instead.

Complete Addon Example
----------------------

An addon should register its types and built-ins when imported, then expose a
small helper that applies its build inputs to the module containing the user's
kernels. For example, ``my_addon.py`` can contain:

.. code:: python

    import ctypes
    from pathlib import Path

    import warp as wp
    import warp.experimental.build

    include_dir = Path(__file__).parent / "include"
    header = include_dir / "my_addon.h"


    class Color(ctypes.Structure):
        _fields_ = [
            ("r", ctypes.c_float),
            ("g", ctypes.c_float),
            ("b", ctypes.c_float),
        ]


    wp.experimental.build.add_native_type(
        Color,
        native_name="my_addon::Color",
        fields="auto",
        initializer="aggregate",
    )
    scale_color = wp.experimental.build.add_builtin(
        "scale_color",
        {"value": Color, "factor": wp.float32},
        Color,
        native_name="my_addon::scale_color",
        scope=__name__,
    )

    _build_options = wp.ModuleBuildOptions(
        include_dirs=[include_dir],
        headers=["my_addon.h"],
        extra_build_dependencies=[header],
    )


    def configure_module(module):
        wp.set_module_build_options(_build_options, key=__name__, module=module)

Users import the addon before compiling kernels that call its built-ins, and
configure each kernel module before its first launch or AOT compilation:

.. code:: python

    import warp as wp

    import my_addon


    @wp.kernel
    def scale_colors(colors: wp.array[my_addon.Color], factor: float):
        tid = wp.tid()
        colors[tid] = my_addon.scale_color(colors[tid], factor)


    my_addon.configure_module(scale_colors.module)

    # A normal wp.launch() now JIT-compiles with the addon's build inputs.
    # For external runtimes, AOT compilation returns the generated artifact.
    artifacts = wp.compile_aot_module(
        scale_colors.module,
        device="cuda",
        use_ptx=True,
    )

Use ``scope=__name__`` to isolate an addon's registrations. Another addon can
register its own ``scale_color`` with the same input types without collisions.
Scopes accept a Python module object or its dotted name; the returned handles
can be re-exported or imported under aliases using ordinary Python imports.
Scoped registrations add no attributes to ``warp``. Native ctypes classes are
also ordinary Python attributes, so addons can expose their own ``Color`` types.

The Python registration scope, exact C++ ``native_name``, and consuming kernel
module are independent. Scopes do not change native names or apply build options.
Two Python scopes still cannot register incompatible layouts for one C++ type
name. Calls without ``scope`` retain the global Warp kernel namespace and should
use package-specific prefixes.

Complete registration before compiling or launching consuming kernels. Kernels
may be declared before registration or before the Warp helpers they call.

Registrations are process-global and equivalent registrations are idempotent.
Recreating a ctypes class on module reload does not make instances of the old
and new Python classes interchangeable.

External CUDA Entry Points
--------------------------

An external runtime can own CUDA launches while Warp compiles the kernel body.
Use ``entry_point_abi="external"`` for an entry point whose arguments are exactly
those declared in Python:

.. code-block:: python

    from tempfile import TemporaryDirectory

    @wp.kernel(
        name="framework_step",
        module="unique",
        entry_point_abi="external",
        enable_backward=False,
    )
    def step(address: wp.uint64, scale: wp.float32):
        my_addon.scale(address, scale)

    my_addon.configure_module(step.module)
    # Retain this owner with the external runtime until its work has completed.
    artifact_directory = TemporaryDirectory(prefix="warp-framework-")
    artifacts = wp.compile_aot_module(
        step.module,
        device="cuda:0",
        module_dir=artifact_directory.name,
        use_ptx=False,
        strip_hash=True,
    )

The addon supplies ``my_addon.scale`` as a registered native function and uses its
own CUDA indexing. Load the returned CUBIN using ``cuModuleLoad`` and resolve
``framework_step`` with ``cuModuleGetFunction``. With ``strip_hash=True``, the
symbol uses the kernel's explicit name without a generated suffix. Without it,
the artifact's generated source records the hashed symbol name.

``strip_hash=True`` also disables automatic artifact refresh. After changing
headers or other build inputs, reapply the addon's configuration and compile into
a fresh directory as shown above. Load the newly returned CUBIN into a new CUDA
module and obtain its function handle; an already loaded module still contains
the old code. Unloading a Warp module alone does not remove an existing stripped
artifact from disk. Retain ``artifact_directory`` with the external runtime's
module owner, then call ``artifact_directory.cleanup()`` after all work completes
and the loaded CUDA module is unloaded. This keeps the artifact paths valid for
the runtime's lifetime.

Pass only the declared arguments to ``cuLaunchKernel``; Warp does not add a
launch-bounds argument, flatten the grid, insert a bounds guard, or impose a
one-dimensional block. :func:`warp.block_dim` returns the total number of threads
in the physical block, including its y and z dimensions. A kernel with no
parameters accepts no launch arguments.
Scalar and registered native-value arguments use their generated C++ value
layout. The caller must match each argument's size and alignment; Python object
addresses are not native argument values.

The external runtime owns CUDA context compatibility, stream ordering, allocation
lifetimes, launch dimensions, and bounds checking. Keep the loaded module and all
referenced allocations alive until its asynchronous work completes. Captured
pointer values refer to the current process and device; a compiled artifact does
not transfer allocation ownership or make those pointers portable.

BVH and mesh queries use per-thread local traversal stacks in CUDA modules
containing either external entry-point ABI. Their storage does not depend on the
compiled ``block_dim``. All kernels in the module use the same query representation,
which can change query performance for ordinary Warp kernels sharing that module.
Use ``module="unique"`` or a separate module for external kernels to preserve the
ordinary kernels' shared-stack implementation.

The ``"external"`` ABI is CUDA-only and forward-only. Its kernels cannot be launched
with :func:`warp.launch`, use :func:`warp.tid`, use Warp tiles, or use Warp's
deterministic lowering. The tile restriction includes register and shared-memory
tiles, tile stacks, and cooperative tile queries, including query construction and
validity checks without advancing the query. It applies both directly and through
user functions: the state of these operations depends on Warp's block and launch
convention, which an external runtime does not provide.
The existing ``"external_constant_params"`` ABI
remains available for runtimes that bind a single Warp struct through the
constant-memory symbol ``params``.

Ahead-of-Time C++/CUDA Workflows
--------------------------------

Warp can compile kernels ahead of time and write the generated CUDA source,
metadata, PTX, or CUBIN files to disk. This is useful when a Python build step
authors and validates kernels, but a native CUDA C++ application owns runtime
execution.

The full AOT workflow is documented in
:ref:`ahead_of_time_compilation_workflows`. The C++ examples under
``warp/examples/cpp/`` show two deployment patterns:

- `00_cubin_launch <https://github.com/NVIDIA/warp/tree/main/warp/examples/cpp/00_cubin_launch>`_
  compiles a Warp kernel to a CUBIN, loads that module with the CUDA Driver API,
  and launches the generated kernel with ``cuLaunchKernel()``.
- `01_source_include <https://github.com/NVIDIA/warp/tree/main/warp/examples/cpp/01_source_include>`_
  includes the generated ``.cu`` source in a CUDA C++ translation unit and
  launches the generated forward and backward kernels directly.

Both examples use ``warp/native/aot.h`` for Warp's generated type definitions,
CUDA setup helpers, and error-checking macros. The generated code also depends
on the native type headers such as ``builtin.h`` that ship in ``warp/native/``.

API Capture Replay from C++
---------------------------

API Capture (APIC) can serialize a captured Warp graph to a ``.wrp`` file plus a
companion module directory. The saved graph can later be loaded from Python or
from a standalone C++ program that links against the Warp native library.

See :ref:`apic_save_load` for the C API surface, serialization format notes, and
current limitations. The C++ examples cover both device families:

- `02_apic_visualization <https://github.com/NVIDIA/warp/tree/main/warp/examples/cpp/02_apic_visualization>`_
  records and saves a CUDA workload in Python. The C++ loader reconstructs a
  CUDA graph, updates named inputs, and replays the frame with
  ``cudaGraphLaunch()``.
- `03_apic_visualization_cpu <https://github.com/NVIDIA/warp/tree/main/warp/examples/cpp/03_apic_visualization_cpu>`_
  captures and replays on the CPU device. The C++ viewer does not link against
  CUDA. It loads recorded CPU kernel objects and replays the graph with
  ``wp_apic_cpu_replay_graph()``.

Native Library Headers
----------------------

The C++ integration examples intentionally use a small native surface:

- ``warp/native/aot.h`` exposes utilities for generated AOT kernels and includes
  Warp's generated type support.
- ``warp/native/warp.h`` declares the core Warp C API exported by the native
  library.
- ``warp/native/warp_clang.h`` declares the experimental CPU block runtime
  binding, module loading, and symbol lookup API exported by ``warp-clang``.
- ``warp/native/apic.h`` declares the APIC graph loading and replay API used by
  ``.wrp`` graph consumers.

Other files in ``warp/native/`` implement Warp's runtime and kernel support
library. They are useful when inspecting generated code, but the examples above
are the recommended starting points for native host integration.

.. _native_library_linking:

Native Library Linking and Version Checks
-----------------------------------------

Windows wheels include ``warp.lib`` beside ``warp.dll`` and
``warp-clang.lib`` beside ``warp-clang.dll``. At build time, link against the
``.lib`` import libraries and deploy the corresponding DLLs. This records
load-time dependencies on the DLLs. On Linux and macOS, link the application
against the Warp and warp-clang shared libraries at build time.

Warp does not currently provide an official ``find_package()`` configuration.
A consuming CMake project that knows the wheel's package location can define
ordinary imported targets. For example, the Windows targets can be defined as:

.. code:: cmake

    set(WARP_PACKAGE_ROOT ".../site-packages/warp")

    add_library(Warp::runtime SHARED IMPORTED)
    set_target_properties(Warp::runtime PROPERTIES
        IMPORTED_LOCATION "${WARP_PACKAGE_ROOT}/bin/warp.dll"
        IMPORTED_IMPLIB "${WARP_PACKAGE_ROOT}/bin/warp.lib"
        INTERFACE_INCLUDE_DIRECTORIES "${WARP_PACKAGE_ROOT}/native"
    )

    add_library(Warp::clang SHARED IMPORTED)
    set_target_properties(Warp::clang PROPERTIES
        IMPORTED_LOCATION "${WARP_PACKAGE_ROOT}/bin/warp-clang.dll"
        IMPORTED_IMPLIB "${WARP_PACKAGE_ROOT}/bin/warp-clang.lib"
        INTERFACE_INCLUDE_DIRECTORIES "${WARP_PACKAGE_ROOT}/native"
    )

    target_link_libraries(my_app PRIVATE Warp::runtime Warp::clang)

On Linux and macOS, set ``IMPORTED_LOCATION`` to the corresponding ``.so`` or
``.dylib`` file and omit ``IMPORTED_IMPLIB``.

The native C APIs and ``.wrp`` format do not currently guarantee backward or
forward compatibility across Warp releases. Build and deploy a native
application with the headers, DLLs or other shared libraries, Windows import
libraries, ``.wrp`` files, and companion module artifacts from the same Warp
release. Mixing these artifacts across releases is unsupported, even when a
particular combination happens to work. Check both linked libraries during
startup before loading a graph or CPU module:

.. code:: cpp

    #include "warp.h"
    #include "warp_clang.h"

    #include <cstring>

    if (wp_init(WP_VERSION_STRING) != 0)
        return 1;
    if (std::strcmp(wp_warp_clang_version(), WP_VERSION_STRING) != 0)
        return 2;

Applications that load CPU object modules through ``wp_load_obj()`` must also
bind the core Warp CPU block runtime after initialization and before loading
the first object:

.. code:: cpp

    if (!wp_llvm_set_cpu_block_runtime(wp_cpu_block_runtime_get_api()))
        return 3;

These checks detect a library that reports a different Warp release, but they
do not establish a stable ABI:

- The Windows loader may reject a missing DLL or symbol before ``main()``, so
  runtime version checks cannot recover from that failure.
- An unchanged C symbol with a changed signature remains unsafe despite the
  version checks.
- Put the matching DLLs beside the executable or configure the DLL search path
  deliberately.
- Linking ``warp-clang.lib`` makes ``warp-clang.dll`` a startup dependency,
  even for a process that later replays only CUDA graphs.
- Both DLLs are included in the same Warp Windows distribution package, such
  as a wheel or conda package, but remain separate libraries.
- CPU APIC callers should include ``warp_clang.h`` for the runtime binding,
  module loading, and symbol lookup declarations instead of copying
  declarations from ``clang.cpp``.

Related Topics
--------------

- :doc:`../basics` covers regular :func:`@wp.func <warp.func>` functions called
  from kernels.
- :doc:`../differentiability` covers custom gradients, custom replay functions,
  tapes, and native-function adjoints.
- :doc:`../runtime` covers runtime kernel creation, CUDA graph capture, and APIC
  save/load.
- :doc:`code_generation` covers generated C++/CUDA source and AOT
  compilation.
