# Neon NVRTC declaration compatibility

Sources extracted from NVIDIA Jitify `jitify.hpp` at commit
`e0a37a6ca8d9ca0f1b185ca3f6e8ecc2c1830960`:
https://github.com/NVIDIA/jitify/blob/e0a37a6ca8d9ca0f1b185ca3f6e8ecc2c1830960/jitify.hpp

The original BSD-3-Clause notice is retained in LICENSE.txt. This overlay is
supplied explicitly to Warp's ModuleBuildOptions.extra_cuda_headers for Neon
modules only. It is not a complete standard library and does not enable host
STL algorithms on a GPU. It supports declarations used by the included Neon
headers. Device code should use Neon operations or maintained cuda::std headers.

Adaptations: limits.h and float.h reuse the definitions already supplied by
Warp's CRT when present. C++ C-header aliases include their canonical headers
to avoid duplicate definitions. jitify_preinclude.h is deliberately excluded:
its rewrites of __host__, try, and catch would change execution-space semantics.
Host-only functional, memory, and initializer_list includes are guarded in Neon
instead of replaced by empty headers. Include <cstddef> in the Neon preamble
because vecAlias.h uses std::size_t without including its declaration.
