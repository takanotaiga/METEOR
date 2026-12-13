#include "autoware/meteor/gather_dynamic_receipt.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <limits>
#include <string>

namespace autoware::meteor
{
namespace
{
class GatherDynamic : public ::testing::Test
{
protected:
  static constexpr int64_t stamp = 1797081375110432714LL;
  GatherDynamicFrame frame{stamp, stamp, stamp - 5000000000LL, stamp - 100, 112, true, true, true};
  float speed{-0.f}, acc{1.5f};
  std::array<float, 32> hist{};
  std::array<float, 13> route{};
  size_t n_hist{32}, n_route{13};
  int checks{};
  bool invert_sign{false};

  void SetUp() override
  {
    hist[0] = -1.f;
    hist[31] = std::numeric_limits<float>::denorm_min();
    route[12] = 1.f;
  }

  std::string record(int64_t requested = stamp)
  {
    return gather_dynamic_receipt(
      requested, frame, {&speed, 1}, {&acc, 1}, {hist.data(), n_hist}, {route.data(), n_route},
      [&](const std::string & name, const float * data, size_t count) {
        ++checks;
        const float zero = 0.f;
        if (name == "v0") {
          return count == 1 && std::memcmp(data, invert_sign ? &zero : &speed, sizeof(float)) == 0;
        }
        if (name == "acc") return data == &acc && count == 1;
        if (name == "ego_hist") return data == hist.data() && count == 32;
        return name == "route" && data == route.data() && count == 13;
      });
  }
};

TEST_F(GatherDynamic, DefaultDisabledAndStrictOptIn)
{
  EXPECT_EQ(gather_dynamic_stamp(0, false, false), 0);
  EXPECT_EQ(gather_dynamic_stamp(stamp, true, true), stamp);
  EXPECT_THROW(gather_dynamic_stamp(stamp, false, true), std::invalid_argument);
  EXPECT_THROW(gather_dynamic_stamp(stamp, true, false), std::invalid_argument);
  EXPECT_THROW(gather_dynamic_stamp(-1, true, true), std::invalid_argument);
  EXPECT_THROW(record(0), std::invalid_argument);
  EXPECT_EQ(checks, 0);
}

TEST_F(GatherDynamic, PreservesExactBinary32OrderAndNoMutation)
{
  const auto before_hist = hist;
  const auto before_route = route;
  const std::string expected =
    "{\"schema\":1,\"source\":\"meteor_rt_h2d_host_checked\",\"stamp_ns\":1797081375110432714,"
    "\"odometry_ns\":1797081375110432714,\"history_start_ns\":1797081370110432714,"
    "\"samples\":112,\"route_ns\":1797081375110432614,\"path_used\":true,"
    "\"full_history\":true,\"routed_ready\":true,\"encoding\":\"ieee754_binary32_hex_msb_first\","
    "\"v0\":{\"count\":1,\"bits\":\"80000000\"},\"acc\":{\"count\":1,\"bits\":\"3fc00000\"},"
    "\"ego_hist\":{\"count\":32,\"bits\":\"bf800000" + std::string(30 * 8, '0') +
    "00000001\"},\"route\":{\"count\":13,\"bits\":\"" + std::string(12 * 8, '0') + "3f800000\"}}";
  EXPECT_EQ(record(), expected);
  EXPECT_EQ(checks, 4);
  EXPECT_EQ(std::memcmp(hist.data(), before_hist.data(), sizeof(hist)), 0);
  EXPECT_EQ(std::memcmp(route.data(), before_route.data(), sizeof(route)), 0);
}

TEST_F(GatherDynamic, RejectsDifferentStagingEvenForSignedZero)
{
  invert_sign = true;
  EXPECT_THROW(record(), std::invalid_argument);
}

TEST_F(GatherDynamic, RejectsNonFiniteValues)
{
  speed = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(record(), std::invalid_argument);
  speed = 0.f;
  route[11] = std::numeric_limits<float>::infinity();
  EXPECT_THROW(record(), std::invalid_argument);
}

TEST_F(GatherDynamic, RejectsTruncatedOrExtraInput)
{
  n_hist = 31;
  EXPECT_THROW(record(), std::invalid_argument);
  n_hist = 32;
  n_route = 14;
  EXPECT_THROW(record(), std::invalid_argument);
}

TEST_F(GatherDynamic, RejectsWrongStampAndFutureSource)
{
  EXPECT_THROW(record(stamp + 1), std::invalid_argument);
  frame.odometry_ns = stamp - 1;
  EXPECT_THROW(record(), std::invalid_argument);
  frame.odometry_ns = stamp;
  frame.route_ns = stamp + 1;
  EXPECT_THROW(record(), std::invalid_argument);
  EXPECT_EQ(checks, 0);
}

TEST_F(GatherDynamic, ExplicitZeroRouteRequiresMatchingFlags)
{
  frame.route_ns = 0;
  frame.path_used = false;
  EXPECT_THROW(record(), std::invalid_argument);
  route[12] = 0.f;
  frame.routed_ready = false;
  EXPECT_NE(record().find("\"route_ns\":0,\"path_used\":false"), std::string::npos);
}
}  // namespace
}  // namespace autoware::meteor
