#include "autoware/meteor/gather_image_pack.hpp"
#include "autoware/meteor/gather_image_receipt.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <sstream>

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

TEST(GatherImageReceipt, FingerprintsTheExactPlanarBytesFromPaddedRgbRows)
{
  std::array<uint8_t, 16> padded{
    1, 25, 100, 3, 27, 102, 255, 255,
    5, 29, 104, 7, 31, 106, 255, 255};
  const cv::Mat input(2, 2, CV_8UC3, padded.data(), 8);
  std::array<uint8_t, 12> output{};
  autoware::meteor::pack_rgb8_chw(input, 2, 2, output.data());
  const std::array<uint8_t, 12> expected{1, 3, 5, 7, 25, 27, 29, 31, 100, 102, 104, 106};
  EXPECT_EQ(output, expected);
  EXPECT_EQ(gather_image_fingerprint(output.data(), output.size()),
    gather_image_fingerprint(expected.data(), expected.size()));
  std::array<uint8_t, 3> smaller{};
  autoware::meteor::pack_rgb8_chw(input, 1, 1, smaller.data());
  const std::array<uint8_t, 3> expected_small{4, 28, 103};
  EXPECT_EQ(smaller, expected_small);
}

TEST(GatherImageReceipt, PreservesExactFrameBytesInJsonSafeForm)
{
  std::ostringstream output;
  autoware::meteor::gather_frame_id_hex(output, "frame_1\"\\\n");
  EXPECT_EQ(output.str(), "6672616d655f31225c0a");
}
