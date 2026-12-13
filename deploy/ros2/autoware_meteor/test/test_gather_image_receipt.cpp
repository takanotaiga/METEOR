#include "autoware/meteor/gather_image_receipt.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>

using autoware::meteor::gather_image_fingerprint;

TEST(GatherImageReceipt, MatchesKnownFnv1aVectors)
{
  const std::array<uint8_t, 6> pixels{'f', 'o', 'o', 'b', 'a', 'r'};
  EXPECT_EQ(gather_image_fingerprint(pixels.data(), 0), 0xcbf29ce484222325ULL);
  EXPECT_EQ(gather_image_fingerprint(pixels.data(), 1), 0xaf63db4c8601ead9ULL);
  EXPECT_EQ(gather_image_fingerprint(pixels.data(), pixels.size()), 0x85944171f73967e8ULL);
}

TEST(GatherImageReceipt, PreservesChannelOrderAndIndependentSlotBoundaries)
{
  const std::array<uint8_t, 12> slots{0, 15, 25, 42, 128, 255, 31, 44, 55, 90, 111, 253};
  auto edited = slots;
  std::swap(edited[0], edited[2]);
  EXPECT_NE(gather_image_fingerprint(slots.data(), 6), gather_image_fingerprint(edited.data(), 6));
  EXPECT_EQ(gather_image_fingerprint(slots.data() + 6, 6),
    gather_image_fingerprint(edited.data() + 6, 6));
}
