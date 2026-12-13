#include "autoware/meteor/utils.hpp"
#include "autoware/meteor/exposure_queue.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

using autoware::meteor::kDetH;
using autoware::meteor::kDetW;

TEST(MeteorUtils, RouteFeaturesProjectRotateAndExtend)
{
  const std::vector<std::array<double, 2>> route{{20, 5}, {20, 18}, {20, 18}, {15, 18}};
  const auto result = autoware::meteor::route_features(route, 21, 8, M_PI_2);
  const std::array<float, 13> expected{0.5, 0.1, 1, 0.1, 1, 0.6, 1, 1.1, 1, 2.1, 1, 4.1, 1};
  for (size_t i = 0; i < result.size(); ++i) EXPECT_NEAR(result[i], expected[i], 1e-5);
}

TEST(MeteorUtils, MissingRouteHasNoPresenceFlag)
{
  const std::array<float, 13> empty{};
  EXPECT_EQ(autoware::meteor::route_features({}, 0, 0, 0), empty);
  EXPECT_EQ(autoware::meteor::route_features({{1, 2}, {1, 2}}, 1, 2, 0), empty);
}

TEST(MeteorUtils, ScaleIntrinsicsPrefersP)
{
  std::array<double, 9> k{1000, 0, 960, 0, 1000, 540, 0, 0, 1};
  std::array<double, 12> p{};
  auto out = autoware::meteor::scale_intrinsics(k, p, 1920, 1080, 768, 432);  // P unset -> K
  EXPECT_FLOAT_EQ(out[0], 400.f);
  EXPECT_FLOAT_EQ(out[2], 384.f);
  EXPECT_FLOAT_EQ(out[4], 400.f);
  EXPECT_FLOAT_EQ(out[5], 216.f);
  EXPECT_FLOAT_EQ(out[8], 1.f);
  p = {800, 0, 900, 0, 0, 800, 500, 0, 0, 0, 1, 0};
  out = autoware::meteor::scale_intrinsics(k, p, 1920, 1080, 768, 432);
  EXPECT_FLOAT_EQ(out[0], 320.f);
  EXPECT_FLOAT_EQ(out[5], 200.f);
}

TEST(MeteorUtils, RasterMatchesPythonReference)
{
  // two points in cell (r=0, c=0), one in (r=10, c=20), one out of range, one with z clipped
  std::vector<std::array<float, 3>> pts = {
    {79.9f, 49.9f, 0.5f}, {79.8f, 49.7f, 1.5f}, {75.9f, 41.9f, 9.f}, {-81.f, 0.f, 0.f}};
  std::vector<float> lb(4 * kDetH * kDetW, -7.f);
  autoware::meteor::raster_lidar_bev(pts, lb.data());
  const size_t plane = kDetH * kDetW;
  EXPECT_FLOAT_EQ(lb[0], std::log1p(2.f));
  EXPECT_FLOAT_EQ(lb[plane], 1.5f);
  EXPECT_FLOAT_EQ(lb[2 * plane], 1.0f);
  EXPECT_FLOAT_EQ(lb[3 * plane], 1.0f);
  const size_t i = 10 * kDetW + 20;
  EXPECT_FLOAT_EQ(lb[plane + i], 4.f);  // clipped
  EXPECT_FLOAT_EQ(lb[3 * plane + i], 1.f);
  EXPECT_FLOAT_EQ(lb[1], 0.f);  // empty cell zeroed
  EXPECT_FLOAT_EQ(lb[plane + 1], 0.f);
}

TEST(MeteorUtils, EgoModeHysteresis)
{
  const float lg[3] = {1.0f, 1.2f, 0.0f};
  EXPECT_EQ(autoware::meteor::select_ego_mode(lg, 3, -1, 0.35f), 1);
  EXPECT_EQ(autoware::meteor::select_ego_mode(lg, 3, 0, 0.35f), 0);  // keeps previous
  EXPECT_EQ(autoware::meteor::select_ego_mode(lg, 3, 2, 0.35f), 1);
}

TEST(MeteorUtils, RiskGridCellCentersMatchTrainingLabels)
{
  using autoware::meteor::grid_index;
  using autoware::meteor::kRiskGrid;
  // Compare every cell with risk_field.py's _GX and _GY, including the axis reversal.
  constexpr int rows = 400, cols = 250;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const auto index = grid_index(r, c, rows, cols);
      const double x = kRiskGrid.origin_x + (index % rows + 0.5) * kRiskGrid.resolution;
      const double y = kRiskGrid.origin_y + (index / rows + 0.5) * kRiskGrid.resolution;
      ASSERT_NEAR(x, 40.0 - (r + 0.5) * 0.2, 2e-6);
      ASSERT_NEAR(y, 25.0 - (c + 0.5) * 0.2, 2e-6);
    }
  }
}

TEST(MeteorUtils, GridIndexAxes)
{
  using autoware::meteor::grid_index;
  // OccupancyGrid origin (-80, -50), width = H along +x: engine (0, 0) is +80 m ahead, +50 m left
  EXPECT_EQ(grid_index(0, 0, kDetH, kDetW), static_cast<size_t>(kDetW - 1) * kDetH + kDetH - 1);
  EXPECT_EQ(grid_index(kDetH - 1, kDetW - 1, kDetH, kDetW), 0u);  // rear right corner
  EXPECT_EQ(grid_index(kDetH - 1, kDetW - 2, kDetH, kDetW), static_cast<size_t>(kDetH));  // +y one row
}

namespace
{
// camera at ego (0, 0, 1.5) looking along +x; optical x = -y_ego, y = -z_ego, z = x_ego
const float kK[9] = {400, 0, 384, 0, 400, 216, 0, 0, 1};
const float kT[16] = {0, -1, 0, 0, 0, 0, -1, 1.5f, 1, 0, 0, 0, 0, 0, 0, 1};
}  // namespace

TEST(MeteorUtils, GroundPoint)
{
  double x = 0, y = 0;
  ASSERT_TRUE(autoware::meteor::ground_point(424, 276, kK, kT, 0.0, x, y));
  EXPECT_NEAR(x, 10.0, 1e-6);
  EXPECT_NEAR(y, -1.0, 1e-6);
  EXPECT_FALSE(autoware::meteor::ground_point(424, 200, kK, kT, 0.0, x, y));  // above horizon
}

TEST(MeteorUtils, LiftUnknown2d)
{
  // bottom centre (424, 276) -> ground (10, -1); a weaker box 0.4 m away is suppressed,
  // a non-obs class and a box below threshold are ignored
  std::vector<std::vector<Box2D>> boxes = {{
    {0, 0.9f, 424, 256, 40, 40}, {0, 0.8f, 440, 256, 40, 40}, {1, 0.9f, 300, 256, 40, 40},
    {0, 0.1f, 300, 256, 40, 40}}};
  std::vector<float> dm(4 * 4, 10.f);
  const auto obs = autoware::meteor::lift_unknown_2d(boxes, kK, kT, dm.data(), 4, 4, 768, 432, 0.3f);
  ASSERT_EQ(obs.size(), 1u);
  EXPECT_NEAR(obs[0].x, 10.f, 1e-4);
  EXPECT_NEAR(obs[0].y, -1.f, 1e-4);
  EXPECT_NEAR(obs[0].width, 0.1f * std::hypot(10.f, 1.f), 1e-4);
}

TEST(MeteorUtils, BoxNms)
{
  // 4.5 x 2 m vehicle; a same-class centre 1 m ahead is a duplicate, a VRU there or 5 m ahead is not
  const std::vector<Box3D> in{
    {0, 0.9f, 10.f, 0.f, 4.5f, 2.f, 0.f}, {0, 0.8f, 11.f, 0.f, 4.5f, 2.f, 0.f},
    {1, 0.7f, 11.f, 0.f, 0.6f, 0.6f, 0.f}, {0, 0.6f, 15.f, 0.f, 4.5f, 2.f, 0.f}};
  const auto out = autoware::meteor::box_nms(in);
  ASSERT_EQ(out.size(), 3u);
  EXPECT_FLOAT_EQ(out[1].x, 11.f);
  EXPECT_EQ(out[1].cls, 1);
  EXPECT_FLOAT_EQ(out[2].x, 15.f);
}

TEST(MeteorUtils, StationaryHeadHealthy)
{
  std::vector<float> flat(100, 0.3f), live(100, 0.f);
  live[3] = 2.f;
  EXPECT_FALSE(autoware::meteor::stationary_head_healthy(flat.data(), flat.size()));
  EXPECT_TRUE(autoware::meteor::stationary_head_healthy(live.data(), live.size()));
}

TEST(MeteorUtils, DecodeOccupancy)
{
  constexpr int C = 10, Z = 2, H = 3, W = 4, plane = Z * H * W;
  std::vector<float> occ(C * plane, -20.f);
  for (int v = 0; v < plane; ++v) occ[v] = 0.f;  // free logit 0, everything else -20: all free
  occ[7 * plane + 0] = 0.5f;                      // vegetation, conf 0.62 < 0.92: dropped
  occ[1 * plane + 1] = 0.5f;                      // obstacle, conf 0.62 > 0.55: kept
  const int v = (1 * H + 2) * W + 3;              // k=1, row=2, col=3
  occ[2 * plane + v] = 10.f;                      // vehicle
  const auto vox = autoware::meteor::decode_occupancy(occ.data(), C, Z, H, W);
  ASSERT_EQ(vox.size(), 2u);
  EXPECT_EQ(vox[0].label, 1);
  EXPECT_NEAR(vox[0].conf, 1.f - 1.f / (1.f + std::exp(0.5f)), 1e-5);
  EXPECT_EQ(vox[1].label, 2);
  EXPECT_FLOAT_EQ(vox[1].x, 39.f);
  EXPECT_FLOAT_EQ(vox[1].y, 38.6f);
  EXPECT_FLOAT_EQ(vox[1].z, -0.4f);
}

TEST(MeteorUtils, DecodeBoxesMeteor2)
{
  // two peaks 1 cell apart: only the stronger survives the 5x5 test; a third 3 cells away stays
  const int H = 20, W = 20;
  std::vector<float> hm(2 * H * W, -10.f), reg(6 * H * W, 0.f);
  hm[5 * W + 5] = 2.f;
  hm[5 * W + 6] = 1.f;
  hm[5 * W + 9] = 0.f;  // sigmoid 0.5
  const size_t c = 5 * W + 5, plane = H * W;
  reg[0 * plane + c] = 0.25f;
  reg[1 * plane + c] = 0.5f;
  reg[2 * plane + c] = std::log(4.f);
  reg[3 * plane + c] = std::log(2.f);
  reg[4 * plane + c] = 1.f;  // sin 2yaw = 1, cos 2yaw = 0 -> yaw = pi/4
  const auto b = autoware::meteor::decode_boxes_meteor2(hm.data(), reg.data(), 2, H, W, 0.3f, 64);
  ASSERT_EQ(b.size(), 2u);
  EXPECT_EQ(b[0].cls, 0);
  EXPECT_NEAR(b[0].sc, 1.f / (1.f + std::exp(-2.f)), 1e-6);
  EXPECT_NEAR(b[0].x, 80.f - 5.25f * 0.4f, 1e-5);
  EXPECT_NEAR(b[0].y, 50.f - 5.5f * 0.4f, 1e-5);
  EXPECT_NEAR(b[0].l, 4.f, 1e-5);
  EXPECT_NEAR(b[0].w, 2.f, 1e-5);
  EXPECT_NEAR(b[0].yaw, M_PI / 4, 1e-6);
  EXPECT_NEAR(b[1].sc, 0.5f, 1e-6);
}

TEST(MeteorUtils, SynchronizedHistoryIsCausal)
{
  using namespace autoware::meteor;
  std::vector<EgoSample> samples;
  for (int i = 0; i <= 9; ++i) samples.push_back({0.5 * i, 2. * i, 0., 0., 4., 500000000LL * i});
  samples.push_back({4.6, 80., 100., 2., 100., 4600000000LL});
  const auto past = synchronized_history(samples, 4500000000LL);
  ASSERT_EQ(past.size(), 10U);
  EXPECT_EQ(past.back().v, 4.);
  const auto h = ego_history(past, 4.5);
  for (size_t i = 0; i < 8; ++i) EXPECT_FLOAT_EQ(h[4 * i], 0.4f);
  EXPECT_EQ(causal_acc(past, 4.5), 0.f);
  EXPECT_TRUE(synchronized_history(samples, 4499999999LL).empty());
  EXPECT_TRUE(synchronized_history(samples, 4500000001LL).empty());
  EXPECT_TRUE(synchronized_history({}, 0).empty());
  EXPECT_FLOAT_EQ(ego_history(past, 4.5 - 1e-8)[28], 0.4f);
}

// Python reference: bevlane/dataset.py rmap_inputs / causal_acc on a synthetic 26-frame drive
// (speed 5 + 0.2 i m/s, yaw rate 0.1 rad/s); the dataset estimates the frame interval as 0.1975 s
TEST(MeteorUtils, EgoHistoryMatchesDataset)
{
  const double pose[26][3] = {{0.0, 0.0, 0.0}, {1.019948959350586, 0.010199829936027527, 0.019999999552965164}, {2.079472064971924, 0.041995059698820114, 0.03999999910593033}, {3.1780972480773926, 0.09697214514017105, 0.05999999865889549}, {4.315305233001709, 0.17670699954032898, 0.07999999821186066}, {5.490529537200928, 0.28276368975639343, 0.10000000149011612}, {6.703155994415283, 0.41669321060180664, 0.11999999731779099}, {7.952524185180664, 0.580032229423523, 0.14000000059604645}, {9.237926483154297, 0.7743018269538879, 0.1599999964237213}, {10.558609962463379, 1.0010061264038086, 0.18000000715255737}, {11.913776397705078, 1.2616313695907593, 0.20000000298023224}, {13.302579879760742, 1.5576444864273071, 0.2199999988079071}, {14.724132537841797, 1.8904916048049927, 0.23999999463558197}, {16.177501678466797, 2.2615976333618164, 0.25999999046325684}, {17.66170883178711, 2.6723639965057373, 0.2800000011920929}, {19.17573356628418, 3.124168634414673, 0.30000001192092896}, {20.71851348876953, 3.618363618850708, 0.3199999928474426}, {22.288944244384766, 4.156274795532227, 0.3400000035762787}, {23.88587760925293, 4.739201068878174, 0.36000001430511475}, {25.508127212524414, 5.368412017822266, 0.3799999952316284}, {27.15446662902832, 6.04514741897583, 0.4000000059604645}, {28.823625564575195, 6.77061653137207, 0.41999998688697815}, {30.514301300048828, 7.545996189117432, 0.4399999976158142}, {32.22515106201172, 8.372430801391602, 0.46000000834465027}, {33.954795837402344, 9.251029968261719, 0.47999998927116394}, {35.701812744140625, 10.182868957519531, 0.5}};
  std::vector<autoware::meteor::EgoSample> s;
  for (int i = 0; i < 26; ++i) s.push_back({i * 0.1975, pose[i][0], pose[i][1], pose[i][2], 5.0 + 0.2 * i});
  const float ref25[32] = {
    0.985914f, 0.330149f, 0.202532f, 0.102713f, 0.936391f, 0.351649f, 0.202532f, 0.108145f,
    0.883644f, 0.333531f, 0.202532f, 0.1146f,   0.833614f, 0.34826f,  0.202532f, 0.121478f,
    0.781375f, 0.336903f, 0.202532f, 0.1296f,   0.73084f,  0.344878f, 0.202532f, 0.138561f,
    0.679108f, 0.340269f, 0.202532f, 0.149116f, 0.628068f, 0.341508f, 0.202532f, 0.161234f};
  auto h = autoware::meteor::ego_history(s, 25 * 0.1975);
  for (int i = 0; i < 32; ++i) EXPECT_NEAR(h[i], ref25[i], 2e-4) << i;
  // frame 3: only row 0 has history, its acceleration needs row 1 -> 0
  const float ref3[4] = {0.540395f, 0.f, 0.202532f, 0.187392f};
  h = autoware::meteor::ego_history(s, 3 * 0.1975);
  for (int i = 0; i < 4; ++i) EXPECT_NEAR(h[i], ref3[i], 2e-4) << i;
  for (int i = 4; i < 32; ++i) EXPECT_EQ(h[i], 0.f) << i;
  EXPECT_NEAR(autoware::meteor::causal_acc(s, 25 * 0.1975, 2 * 0.1975), 1.0126582f, 1e-4);
  EXPECT_EQ(autoware::meteor::causal_acc(s, 0.1975, 2 * 0.1975), 0.f);  // history too short
}

TEST(MeteorUtils, ArgmaxAndExpectedDepth)
{
  const float x[3 * 2] = {0.f, 5.f, 2.f, 1.f, 1.f, 0.f};  // [C=3, plane=2]: pixel 0 = (0, 2, 1)
  uint8_t out[2];
  autoware::meteor::argmax_channels(x, 3, 2, out);
  EXPECT_EQ(out[0], 1);
  EXPECT_EQ(out[1], 0);
  const auto bins = autoware::meteor::depth_bins(64, 1.5f, 90.f);
  EXPECT_NEAR(bins.front(), 1.5f, 1e-5);
  EXPECT_NEAR(bins.back(), 90.f, 1e-3);
  std::vector<float> lg(64 * 1, -50.f);
  lg[10] = 50.f;  // all mass on bin 10
  float d;
  autoware::meteor::expected_depth(lg.data(), 64, 1, bins.data(), &d);
  EXPECT_NEAR(d, bins[10], 1e-4);
}

TEST(MeteorSync, InterleavedExposureNotOverwrittenByNextImage)
{
  // One camera advances while the final view of the old exposure is delayed.
  // A latest-image snapshot loses exposure 100 under this callback order.
  autoware::meteor::ExposureQueue<int, int> q(8, 4);
  for (int i = 0; i < 8; ++i) {
    q.info(100, i, 100);
    if (i < 7) q.image(100, i, 100);
  }
  q.image(200, 0, 200);
  q.info(200, 0, 200);
  EXPECT_FALSE(q.can_take(300));
  q.image(100, 7, 100);
  EXPECT_FALSE(q.can_take(99));
  ASSERT_TRUE(q.can_take(100));
  for (int i = 1; i < 8; ++i) {
    q.image(200, i, 200);
    q.info(200, i, 200);
  }
  ASSERT_EQ(q.size(), 2U);
  for (int t : {100, 200}) {
    ASSERT_TRUE(q.can_take(300));
    const auto group = q.take();
    EXPECT_EQ(group.stamp_ns, t);
    EXPECT_EQ(group.missing, 0U);
    EXPECT_FALSE(group.duplicate);
    for (int i = 0; i < 8; ++i) {
      EXPECT_EQ(group.images[i], t);
      EXPECT_EQ(group.infos[i], t);
    }
  }
  EXPECT_FALSE(q.can_take(300));
}

TEST(MeteorSync, ExactCameraInfoAndDuplicateHandling)
{
  autoware::meteor::ExposureQueue<int, int> q(1, 4);
  q.image(100, 0, 1);
  q.info(101, 0, 2);
  EXPECT_FALSE(q.can_take(101));
  q.image(100, 0, 3);
  EXPECT_EQ(q.duplicates(), 1U);
  EXPECT_FALSE(q.can_take(101));
  q.info(100, 0, 4);
  ASSERT_TRUE(q.can_take(101));
  const auto group = q.take();
  EXPECT_TRUE(group.duplicate);
  EXPECT_EQ(group.images[0], 1);
  EXPECT_EQ(group.infos[0], 4);
  q.info(100, 0, 5);
  EXPECT_EQ(q.late(), 1U);
  EXPECT_EQ(q.size(), 1U);
  q.info(101, 0, 6);
  q.image(101, 0, 7);
  ASSERT_TRUE(q.can_take(101));
  EXPECT_TRUE(q.take().duplicate);
}

TEST(MeteorSync, MissingViewAndOverloadAreExplicit)
{
  autoware::meteor::ExposureQueue<int, int> q(2, 2);
  q.info(90, 0, 1);
  q.image(90, 0, 1);
  for (int i = 0; i < 2; ++i) {
    q.info(100, i, 1);
    q.image(100, i, 1);
  }
  ASSERT_TRUE(q.can_take(110));
  const auto missing = q.take();
  EXPECT_EQ(missing.stamp_ns, 90);
  EXPECT_EQ(missing.missing, 2U);
  EXPECT_FALSE(q.image(200, 0, 2));
  const auto loss = q.image(300, 0, 3);
  ASSERT_TRUE(loss);
  EXPECT_EQ(loss->stamp_ns, 100);
  EXPECT_EQ(loss->missing, 0U);
  EXPECT_EQ(q.size(), 2U);
}

TEST(MeteorSync, NativeHistoryUsesExactTimeForGapsAndTrimming)
{
  using namespace autoware::meteor;
  constexpr int64_t start = 1700000000000000000LL;
  std::vector<EgoSample> s;
  const auto push = [&](int64_t ns) {
    return append_native_odometry(s, {ns / 1e9, 1., 0., 0., 1., ns});
  };
  for (int i = 0; i <= 11; ++i) ASSERT_TRUE(push(start + 500000000LL * i));
  ASSERT_EQ(s.size(), 12U);  // exactly 5 s since sample 1; keep its predecessor
  const int64_t last = s.back().stamp_ns;
  EXPECT_FALSE(push(last));
  EXPECT_FALSE(push(last - 1));
  ASSERT_EQ(s.size(), 12U);
  ASSERT_TRUE(push(last + 1));
  ASSERT_EQ(s.size(), 12U);
  EXPECT_EQ(s.front().stamp_ns, start + 500000000LL);
  EXPECT_EQ(s.back().stamp_ns, last + 1);
  ASSERT_TRUE(push(last + 1 + 500000001LL));
  ASSERT_EQ(s.size(), 1U);
  EXPECT_EQ(s.front().stamp_ns, last + 500000002LL);
}

TEST(MeteorSync, NativeClockDescribesRetainedRowsOnly)
{
  using namespace autoware::meteor;
  constexpr int64_t start = 1700000000000000000LL;
  std::vector<EgoSample> s;
  const auto push = [&](int64_t ns) {
    return append_native_odometry(s, {ns / 1e9, 0., 0., 0., 0., ns});
  };
  EXPECT_EQ(native_history_clock_json(s), "null");
  ASSERT_TRUE(push(start));
  ASSERT_TRUE(push(start + 1));
  ASSERT_TRUE(push(start + 500000001));
  ASSERT_TRUE(push(start + 500000002));
  EXPECT_EQ(
    native_history_clock_json(native_history_at(s, start + 500000001)),
    R"({"count":3,"first_ns":1700000000000000000,"last_ns":1700000000500000001,)"
    R"("span_ns":500000001,"min_gap_ns":1,"max_gap_ns":500000000})");
  ASSERT_TRUE(push(start + 1000000003));  // +500000001 ns resets, do not attest the gap before it
  EXPECT_EQ(
    native_history_clock_json(s),
    R"({"count":1,"first_ns":1700000001000000003,"last_ns":1700000001000000003,)"
    R"("span_ns":0,"min_gap_ns":0,"max_gap_ns":0})");
}

TEST(MeteorSync, LaggedExposureClockUsesTheActualRetainedPredecessor)
{
  using namespace autoware::meteor;
  std::vector<EgoSample> s;
  for (int64_t i = 0; i < 12; ++i) {
    ASSERT_TRUE(append_native_odometry(s, {0., 0., 0., 0., 0., i * 500000000LL}));
  }
  const auto a = native_history_at(s, 5000000000LL);
  ASSERT_TRUE(append_native_odometry(s, {0., 0., 0., 0., 0., 5500000001LL}));
  const auto b = native_history_at(s, 5000000000LL);
  EXPECT_EQ(
    native_history_clock_json(a),
    R"({"count":11,"first_ns":0,"last_ns":5000000000,"span_ns":5000000000,)"
    R"("min_gap_ns":500000000,"max_gap_ns":500000000})");
  EXPECT_EQ(
    native_history_clock_json(b),
    R"({"count":10,"first_ns":500000000,"last_ns":5000000000,"span_ns":4500000000,)"
    R"("min_gap_ns":500000000,"max_gap_ns":500000000})");
}

TEST(MeteorSync, NativeHistoryUsesExposureRelativeTimeThroughFeatures)
{
  using namespace autoware::meteor;
  constexpr int64_t start = 1700000000000000000LL;
  constexpr int64_t end = start + 500000000LL;
  std::vector<EgoSample> s;
  const auto push = [&](int64_t ns, double x, double v) {
    return append_native_odometry(s, {ns / 1e9, x, 0., 0., v, ns});
  };
  ASSERT_TRUE(push(start - 500000000, 0., 0.));  // -0.5 s knot is inside, not the first sample
  ASSERT_TRUE(push(start, 1., 1.));
  ASSERT_TRUE(push(start + 1, 2., 1.));
  ASSERT_TRUE(push(start + 100000000, 2., 2.));
  ASSERT_TRUE(push(start + 100000001, 2., 3.));
  ASSERT_TRUE(push(end, 3., 4.));
  ASSERT_TRUE(push(end + 1, 99., 99.));
  EXPECT_TRUE(native_history_at(s, end - 1).empty());
  const auto past = native_history_at(s, end);
  ASSERT_EQ(past.size(), 6U);
  EXPECT_EQ(past.back().stamp_ns, end);
  EXPECT_EQ(past.back().t, 0.);
  for (size_t i = 1; i < past.size(); ++i) EXPECT_TRUE(past[i - 1].t < past[i].t);
  EXPECT_FLOAT_EQ(ego_history(past, 0.)[0], 0.4f);  // x=1 at -0.5, not x=2 at -0.5 + 1 ns
  EXPECT_FLOAT_EQ(causal_acc(past, 0.), 5.f);       // v=2 at -0.4, not v=3 at -0.4 + 1 ns
  EXPECT_EQ(s.front().stamp_ns, start - 500000000);
  EXPECT_EQ(s.back().stamp_ns, end + 1);
  EXPECT_EQ(s.back().t, (end + 1) / 1e9);
}

TEST(MeteorSync, NanosecondPrecisionAtUnixEpoch)
{
  using namespace autoware::meteor;
  const int64_t stamp = 1797041570000000123LL;
  std::vector<EgoSample> samples{{stamp * 1e-9, 1., 0., 0., 1., stamp},
                                {stamp * 1e-9, 2., 0., 0., 2., stamp + 1}};
  const auto through = synchronized_history(samples, stamp);
  ASSERT_EQ(through.size(), 1U);
  EXPECT_EQ(through.back().v, 1.);
  EXPECT_TRUE(synchronized_history(samples, stamp - 1).empty());
}
