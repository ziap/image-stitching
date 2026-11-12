#pragma once

#include <cstdio>
#include <format>
#include <string>
#include <utility>

// Stand-in for C++23 std::println, whose <print> header needs GCC 14+
// (newer than Colab's default compiler).
template <class... Args>
inline auto println(std::FILE* out, std::format_string<Args...> fmt, Args&&... args) -> void {
  auto line = std::format(fmt, std::forward<Args>(args)...);
  line += '\n';
  std::fputs(line.c_str(), out);
}
