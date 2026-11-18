#pragma once
#include <climits>
namespace __jitify_stddef_ns {
#if __cplusplus >= 201103L
typedef decltype(nullptr) nullptr_t;
#if defined(_MSC_VER)
  typedef double max_align_t;
#elif defined(__APPLE__)
  typedef long double max_align_t;
#else
  // Define max_align_t to match the GCC definition.
  typedef struct {
    long long __jitify_max_align_nonce1
        __attribute__((__aligned__(__alignof__(long long))));
    long double __jitify_max_align_nonce2
        __attribute__((__aligned__(__alignof__(long double))));
  } max_align_t;
#endif
#endif  // __cplusplus >= 201103L
#if __cplusplus >= 201703L
enum class byte : unsigned char {};
#endif  // __cplusplus >= 201703L
} // namespace __jitify_stddef_ns
namespace std {
  // NVRTC provides built-in definitions of ::size_t and ::ptrdiff_t.
  using ::size_t;
  using ::ptrdiff_t;
  using namespace __jitify_stddef_ns;
} // namespace std
using namespace __jitify_stddef_ns;
