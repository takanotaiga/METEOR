#ifndef AUTOWARE__METEOR__GATHER_IMAGE_RECEIPT_HPP_
#define AUTOWARE__METEOR__GATHER_IMAGE_RECEIPT_HPP_

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string_view>

namespace autoware::meteor
{

// Fingerprint the exact packed RGB8 bytes, not the ROS encoding/padding or an
// image saved independently by the simulator. For replay comparison, not security.
inline uint64_t gather_image_fingerprint(const uint8_t * pixels, size_t bytes) noexcept
{
  uint64_t hash = 14695981039346656037ULL;
  for (size_t i = 0; i < bytes; ++i) {
    hash ^= pixels[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

// JSON-safe byte representation; do not normalize, trim or alias frame names.
inline void gather_frame_id_hex(std::ostream & out, std::string_view frame_id)
{
  constexpr char digits[] = "0123456789abcdef";
  for (const unsigned char byte : frame_id) {
    out << digits[byte >> 4] << digits[byte & 15];
  }
}

}  // namespace autoware::meteor

#endif  // AUTOWARE__METEOR__GATHER_IMAGE_RECEIPT_HPP_
