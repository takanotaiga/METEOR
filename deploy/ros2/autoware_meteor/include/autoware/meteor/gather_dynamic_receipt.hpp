#ifndef AUTOWARE__METEOR__GATHER_DYNAMIC_RECEIPT_HPP_
#define AUTOWARE__METEOR__GATHER_DYNAMIC_RECEIPT_HPP_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace autoware::meteor
{

// Diagnostic only: the caller checks the engine's staged host bytes after infer()
// synchronized, on the same worker before any subsequent call. Not a GPU readback.
struct GatherFloatView
{
  const float * data;
  size_t count;
};

inline int64_t gather_dynamic_stamp(int64_t requested, bool strict, bool route_enabled)
{
  if (requested < 0 || (requested && (!strict || !route_enabled))) {
    throw std::invalid_argument("Dynamic receipt needs strict Gather and a route input");
  }
  return requested;
}

struct GatherDynamicFrame
{
  int64_t stamp_ns;
  int64_t odometry_ns;
  int64_t history_start_ns;
  int64_t route_ns;  // zero when no path was used
  size_t samples;
  bool path_used;
  bool full_history;
  bool routed_ready;
};

template<class Match>
std::string gather_dynamic_receipt(
  int64_t requested, const GatherDynamicFrame & frame, GatherFloatView v0,
  GatherFloatView acc, GatherFloatView history, GatherFloatView route, Match matches_staged)
{
  static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
  if (requested <= 0 || frame.stamp_ns != requested || frame.odometry_ns != requested ||
      frame.history_start_ns <= 0 || frame.history_start_ns > requested || frame.samples == 0 ||
      frame.route_ns < 0 || frame.route_ns > requested || frame.path_used != (frame.route_ns != 0)) {
    throw std::invalid_argument("Dynamic receipt: incompatible stamps");
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out << "{\"schema\":1,\"source\":\"meteor_rt_h2d_host_checked\",\"stamp_ns\":" << frame.stamp_ns
      << ",\"odometry_ns\":" << frame.odometry_ns << ",\"history_start_ns\":" << frame.history_start_ns
      << ",\"samples\":" << frame.samples << ",\"route_ns\":" << frame.route_ns
      << std::boolalpha << ",\"path_used\":" << frame.path_used
      << ",\"full_history\":" << frame.full_history << ",\"routed_ready\":" << frame.routed_ready
      << ",\"encoding\":\"ieee754_binary32_hex_msb_first\"";
  const auto field = [&](const char * name, GatherFloatView v, size_t required) {
    if (!v.data || v.count != required || !matches_staged(name, v.data, required)) {
      throw std::invalid_argument("Dynamic receipt: missing or mismatched host input");
    }
    out << ",\"" << name << "\":{\"count\":" << v.count << ",\"bits\":\"";
    constexpr char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < v.count; ++i) {
      uint32_t word;
      std::memcpy(&word, v.data + i, sizeof(word));
      if ((word & 0x7f800000u) == 0x7f800000u) {
        throw std::invalid_argument("Dynamic receipt: non-finite host input");
      }
      for (int shift = 28; shift >= 0; shift -= 4) out << digits[(word >> shift) & 15u];
    }
    out << "\"}";
  };
  field("v0", v0, 1);
  field("acc", acc, 1);
  field("ego_hist", history, 32);
  field("route", route, 13);
  if (frame.routed_ready != (frame.full_history && route.data[12] == 1.f) ||
      (!frame.path_used && route.data[12] != 0.f)) {
    throw std::invalid_argument("Dynamic receipt: inconsistent route state");
  }
  out << '}';
  return out.str();
}

}  // namespace autoware::meteor

#endif  // AUTOWARE__METEOR__GATHER_DYNAMIC_RECEIPT_HPP_
