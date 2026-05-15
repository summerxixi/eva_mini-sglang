#pragma once

// Portability for MINISGL_SOURCE_LOCATION:
// GCC < 10 needs <experimental/source_location>, and nvcc + GCC host compiler
// may not support C++20 consteval semantics properly.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 10
#define MINISGL_SOURCE_LOCATION std::experimental::source_location
#define MINISGL_SOURCE_LOCATION_HEADER <experimental/source_location>
#elif __has_include(<source_location>)
#define MINISGL_SOURCE_LOCATION std::source_location
#define MINISGL_SOURCE_LOCATION_HEADER <source_location>
#else
#define MINISGL_SOURCE_LOCATION std::experimental::source_location
#define MINISGL_SOURCE_LOCATION_HEADER <experimental/source_location>
#endif

// ref:
// https://forums.developer.nvidia.com/t/c-20s-source-location-compilation-error-when-using-nvcc-12-1/258026/3
#ifdef __CUDACC__
#pragma push_macro("__cpp_consteval")
#pragma push_macro("_NODISCARD")
#pragma push_macro("__builtin_LINE")

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wbuiltin-macro-redefined"
#define __cpp_consteval 201811L
#pragma clang diagnostic pop

#ifdef _NODISCARD
#undef _NODISCARD
#define _NODISCARD
#endif

#define consteval constexpr

#include MINISGL_SOURCE_LOCATION_HEADER

#undef consteval
#pragma pop_macro("__cpp_consteval")
#pragma pop_macro("_NODISCARD")
#else
#include MINISGL_SOURCE_LOCATION_HEADER
#endif

#include <dlpack/dlpack.h>

#include <sstream>
#include <string>
#include <type_traits>
#include <utility>

namespace host {

struct PanicError : public std::runtime_error {
public:
  // copy and move constructors
  PanicError(std::string msg) : runtime_error(msg), m_message(std::move(msg)) {}
  auto detail() const -> std::string_view {
    const auto sv = std::string_view{m_message};
    const auto pos = sv.find(": ");
    return pos == std::string_view::npos ? sv : sv.substr(pos + 2);
  }

private:
  std::string m_message;
};

template <typename... Args>
[[noreturn]]
inline auto panic(MINISGL_SOURCE_LOCATION location, Args &&...args) -> void {
  std::ostringstream os;
  os << "Runtime check failed at " << location.file_name() << ":"
     << location.line();
  if constexpr (sizeof...(args) > 0) {
    os << ": ";
    (os << ... << std::forward<Args>(args));
  } else {
    os << " in " << location.function_name();
  }
  throw PanicError(std::move(os).str());
}

template <typename... Args> struct Panic {
  explicit Panic(Args &&...args, MINISGL_SOURCE_LOCATION location =
                                     MINISGL_SOURCE_LOCATION::current()) {
    [[unlikely]];
    ::host::panic(location, std::forward<Args>(args)...);
  }
  [[noreturn]] ~Panic() { std::terminate(); }
};

template <typename... Args> struct RuntimeCheck {
  template <typename T>
  explicit RuntimeCheck(
      T &&condition, Args &&...args,
      MINISGL_SOURCE_LOCATION location = MINISGL_SOURCE_LOCATION::current()) {
    if (!condition) {
      [[unlikely]];
      ::host::panic(location, std::forward<Args>(args)...);
    }
  }
};

template <typename T, typename... Args>
explicit RuntimeCheck(T &&, Args &&...) -> RuntimeCheck<Args...>;

template <typename... Args> explicit Panic(Args &&...) -> Panic<Args...>;

template <typename T, typename U,
          typename = std::enable_if_t<std::is_integral_v<T> && std::is_integral_v<U>>>
inline constexpr auto div_ceil(T a, U b) {
  return (a + b - 1) / b;
}

inline auto dtype_bytes(DLDataType dtype) -> std::size_t {
  return static_cast<std::size_t>(dtype.bits / 8);
}

namespace pointer {

template <typename T, typename... U>
inline auto offset(T *ptr, U... offset) -> void * {
  static_assert(std::is_same_v<T, void>,
                "Pointer arithmetic is only allowed for void* pointers");
  static_assert((std::is_integral_v<U> && ...),
                "All offsets must be integral types");
  return static_cast<char *>(ptr) + (... + offset);
}

template <typename T, typename... U>
inline auto offset(const T *ptr, U... offset) -> const void * {
  static_assert(std::is_same_v<T, void>,
                "Pointer arithmetic is only allowed for void* pointers");
  static_assert((std::is_integral_v<U> && ...),
                "All offsets must be integral types");
  return static_cast<const char *>(ptr) + (... + offset);
}

} // namespace pointer

} // namespace host
