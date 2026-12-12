// Receiver-side checks for the rectified, eight-view METEOR2 Gather benchmark.
// No calibration is learned from the first sample or written into a model input.
#ifndef AUTOWARE__METEOR__GATHER_CAMERA_CONTRACT_HPP_
#define AUTOWARE__METEOR__GATHER_CAMERA_CONTRACT_HPP_

#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2/buffer_core.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace autoware::meteor
{

class GatherCameraContract
{
  static constexpr size_t slots = 8;
  static constexpr uint32_t width = 1600;
  static constexpr uint32_t height = 900;
  // Allow float conversion in a static simulator transform. Any later change in
  // the actual model tensor is rejected, even within this initial tolerance.
  static constexpr double tf_tolerance = 1e-6;

  struct Slot
  {
    std::string frame;
    std::array<double, 9> k;
    std::array<double, 12> p;
    std::array<double, 12> transform;
  };
  std::array<Slot, slots> expected_;
  int64_t previous_ns_ = 0;

  static bool same_pose(const Slot & a, const Slot & b)
  {
    return std::equal(a.transform.begin(), a.transform.end(), b.transform.begin(),
      [](double x, double y) {return std::abs(x - y) <= 2 * tf_tolerance;});
  }

  static bool rigid(const std::array<double, 12> & t)
  {
    for (const auto x : t) {
      if (!std::isfinite(x) || std::abs(x) > std::numeric_limits<float>::max()) return false;
    }
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j <= i; ++j) {
        double dot = 0;
        for (size_t k = 0; k < 3; ++k) dot += t[4 * i + k] * t[4 * j + k];
        if (std::abs(dot - (i == j ? 1.0 : 0.0)) > tf_tolerance) return false;
      }
    }
    const double det = t[0] * (t[5] * t[10] - t[6] * t[9]) -
      t[1] * (t[4] * t[10] - t[6] * t[8]) + t[2] * (t[4] * t[9] - t[5] * t[8]);
    return det > 0;
  }

public:
  GatherCameraContract(
    const std::vector<std::string> & frames, const std::vector<double> & intrinsics,
    const std::vector<double> & extrinsics, const std::vector<std::string> & image_topics,
    const std::vector<std::string> & info_topics)
  {
    if (frames.size() != slots || intrinsics.size() != slots * 4 ||
        extrinsics.size() != slots * 12 || image_topics.size() != slots ||
        info_topics.size() != slots) {
      throw std::invalid_argument("Gather requires eight calibrated camera slots");
    }
    std::set<std::string> topics, ids;
    for (size_t i = 0; i < slots; ++i) {
      if (frames[i].empty() || frames[i].front() == '/' || !ids.insert(frames[i]).second ||
          image_topics[i].empty() || info_topics[i].empty() ||
          !topics.insert(image_topics[i]).second || !topics.insert(info_topics[i]).second) {
        throw std::invalid_argument("Missing or repeated Gather identity on slot " + std::to_string(i));
      }
      const auto * k = intrinsics.data() + i * 4;
      // scale_intrinsics casts to float before downsampling K to the model resolution.
      const auto focal = [](double x) {
        return x >= std::numeric_limits<float>::min() && x <= std::numeric_limits<float>::max();
      };
      if (!(focal(k[0]) && focal(k[1]) &&
            k[2] >= 0 && k[2] < width && k[3] >= 0 && k[3] < height)) {
        throw std::invalid_argument("Invalid Gather intrinsics on slot " + std::to_string(i));
      }
      auto & s = expected_[i];
      s.frame = frames[i];
      s.k = {k[0], 0, k[2], 0, k[1], k[3], 0, 0, 1};
      s.p = {k[0], 0, k[2], 0, 0, k[1], k[3], 0, 0, 0, 1, 0};
      std::copy_n(extrinsics.begin() + i * 12, 12, s.transform.begin());
      if (!rigid(s.transform)) {
        throw std::invalid_argument("Invalid Gather transform on slot " + std::to_string(i));
      }
      for (size_t j = 0; j < i; ++j) {
        if (same_pose(s, expected_[j])) {
          throw std::invalid_argument("Repeated Gather pose on slot " + std::to_string(i));
        }
      }
    }
  }

  // Validate the wire representation before rclcpp::Time can throw or normalize it.
  static bool valid_stamp(const builtin_interfaces::msg::Time & t)
  {
    return t.sec >= 0 && t.nanosec < 1000000000U && (t.sec || t.nanosec);
  }

  void check_exposure(int64_t stamp_ns, int64_t odometry_ns)
  {
    if (stamp_ns <= previous_ns_ || stamp_ns != odometry_ns) {
      throw std::runtime_error("Invalid Gather exposure or odometry stamp");
    }
    previous_ns_ = stamp_ns;
  }

  void check_camera(
    size_t i, const sensor_msgs::msg::Image & image, const sensor_msgs::msg::CameraInfo & info) const
  {
    const auto & slot = expected_.at(i);
    const auto & stamp = image.header.stamp;
    if (previous_ns_ <= 0 || !valid_stamp(stamp) ||
        stamp.sec * 1000000000LL + stamp.nanosec != previous_ns_ ||
        stamp != info.header.stamp || image.header.frame_id != slot.frame ||
        info.header.frame_id != slot.frame) {
      throw std::runtime_error("Gather identity or timestamp mismatch on slot " + std::to_string(i));
    }
    if (image.width != width || image.height != height || info.width != width ||
        info.height != height || image.encoding != "rgb8" || image.step != width * 3 ||
        image.data.size() != width * height * 3) {
      throw std::runtime_error("Invalid Gather RGB layout on slot " + std::to_string(i));
    }
    constexpr std::array<double, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const auto & roi = info.roi;
    if (info.k != slot.k || info.p != slot.p || info.r != identity ||
        info.distortion_model != "plumb_bob" || info.d.size() != 5 ||
        !std::all_of(info.d.begin(), info.d.end(), [](double d) {return d == 0;}) ||
        info.binning_x > 1 || info.binning_y > 1 || roi.x_offset || roi.y_offset ||
        roi.width || roi.height || roi.do_rectify) {
      throw std::runtime_error("Gather rectified calibration mismatch on slot " + std::to_string(i));
    }
  }

  geometry_msgs::msg::TransformStamped lookup_transform(
    const tf2::BufferCore & buffer, size_t i) const
  {
    if (previous_ns_ <= 0) throw std::logic_error("Missing Gather exposure");
    const auto & frame = expected_.at(i).frame;
    // A dynamic singleton stamped zero can look static in a latest-only lookup.
    // Use only the exposure-time pose. The latest query can only veto the result.
    const tf2::TimePoint exposure{std::chrono::nanoseconds(previous_ns_)};
    const auto sample = buffer.lookupTransform(frame, "base_link", exposure);
    const auto latest = buffer.lookupTransform(frame, "base_link", tf2::TimePointZero);
    if (latest.header.stamp.sec || latest.header.stamp.nanosec ||
        latest.transform != sample.transform) {
      throw std::runtime_error("Non-static Gather TF on slot " + std::to_string(i));
    }
    return sample;
  }

  void check_transform(
    size_t i, const std::array<float, 16> & observed,
    const std::array<float, 16> * cached) const
  {
    const auto & expected = expected_.at(i).transform;
    if ((cached && observed != *cached) ||
        !std::equal(expected.begin(), expected.end(), observed.begin(),
          [](double x, float y) {return std::abs(x - y) <= tf_tolerance;})) {
      throw std::runtime_error("Gather static TF mismatch on slot " + std::to_string(i));
    }
  }
};

}  // namespace autoware::meteor

#endif  // AUTOWARE__METEOR__GATHER_CAMERA_CONTRACT_HPP_
