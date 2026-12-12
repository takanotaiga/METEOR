// Exact-time camera grouping for simulated sensor data. The caller serializes
// access. Each slot's image and camera-info streams are independently ordered.
#ifndef AUTOWARE__METEOR__EXPOSURE_QUEUE_HPP_
#define AUTOWARE__METEOR__EXPOSURE_QUEUE_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace autoware::meteor
{

template<class Image, class Info>
class ExposureQueue
{
public:
  using Clock = std::chrono::steady_clock;

  struct Exposure
  {
    Exposure(int64_t t, size_t n) : stamp_ns(t), images(n), infos(n), missing(2 * n) {}
    int64_t stamp_ns;
    std::vector<Image> images;
    std::vector<Info> infos;
    size_t missing;
    bool duplicate = false;
    Clock::time_point first = Clock::now();
  };

  struct Loss
  {
    int64_t stamp_ns;
    size_t missing;
  };

  ExposureQueue(size_t slots, size_t depth) : slots_(slots), depth_(depth)
  {
    if (!slots || !depth) throw std::invalid_argument("empty sensor rig or queue");
  }

  std::optional<Loss> image(int64_t stamp_ns, size_t index, Image image)
  {
    return put(stamp_ns, index, std::move(image), &Exposure::images);
  }

  std::optional<Loss> info(int64_t stamp_ns, size_t index, Info info)
  {
    return put(stamp_ns, index, std::move(info), &Exposure::infos);
  }

  // Preserve ordering while a slot lags. Once every topic has delivered a
  // newer exposure, a missing message from an older sequence cannot arrive.
  bool can_take(int64_t latest_odometry_ns) const
  {
    if (groups_.empty()) return false;
    const auto & front = *groups_.begin();
    if (!front.second.missing) return front.first <= latest_odometry_ns;
    for (const auto & entry : groups_) {
      if (!entry.second.missing) return true;
    }
    return false;
  }

  Exposure take()
  {
    auto oldest = groups_.begin();
    retired_ = oldest->first;
    Exposure value = std::move(oldest->second);
    groups_.erase(oldest);
    return value;
  }

  size_t size() const { return groups_.size(); }
  uint64_t duplicates() const { return duplicates_; }
  uint64_t late() const { return late_; }

private:
  template<class T>
  std::optional<Loss> put(
    int64_t stamp_ns, size_t index, T msg, std::vector<T> Exposure::* field)
  {
    if (index >= slots_ || !msg) throw std::invalid_argument("invalid exposure slot");
    if (retired_ && stamp_ns <= *retired_) {
      ++late_;
      return {};
    }
    auto & group = groups_.try_emplace(stamp_ns, stamp_ns, slots_).first->second;
    auto & slot = (group.*field)[index];
    if (slot) {
      group.duplicate = true;
      ++duplicates_;
    } else {
      slot = std::move(msg);
      --group.missing;
    }
    if (groups_.size() <= depth_) return {};
    const Loss loss{groups_.begin()->first, groups_.begin()->second.missing};
    take();
    return loss;
  }

  size_t slots_, depth_;
  std::map<int64_t, Exposure> groups_;
  std::optional<int64_t> retired_;
  uint64_t late_ = 0, duplicates_ = 0;
};
}  // namespace autoware::meteor
#endif  // AUTOWARE__METEOR__EXPOSURE_QUEUE_HPP_
