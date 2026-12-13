#include "autoware/meteor/gather_camera_contract.hpp"

#include <gtest/gtest.h>

#include <limits>

#ifdef METEOR_TEST_CDR
#include "autoware/meteor/exposure_queue.hpp"
#include "autoware/meteor/utils.hpp"

#include <nav_msgs/msg/detail/odometry__rosidl_typesupport_fastrtps_cpp.hpp>
#include <sensor_msgs/msg/detail/camera_info__rosidl_typesupport_fastrtps_cpp.hpp>
#include <sensor_msgs/msg/detail/image__rosidl_typesupport_fastrtps_cpp.hpp>
#include <tf2/utils.hpp>

#include <memory>
#endif

namespace
{
using autoware::meteor::GatherCameraContract;

// Synthetic calibration only. No node, middleware, transform listener or GPU is needed.
struct Rig
{
  std::vector<std::string> frames, images, infos;
  std::vector<double> intrinsics, extrinsics;

  Rig()
  {
    for (int i = 0; i < 8; ++i) {
      frames.push_back("optical_" + std::to_string(i));
      images.push_back("/rgb/" + std::to_string(i));
      infos.push_back("/info/" + std::to_string(i));
      intrinsics.insert(intrinsics.end(), {600., 610., 800., 450.});
      extrinsics.insert(extrinsics.end(), {1., 0., 0., i * 0.1, 0., 1., 0., 0., 0., 0., 1., 0.});
    }
  }

  GatherCameraContract contract() const
  {
    return {frames, intrinsics, extrinsics, images, infos};
  }
};

struct Pair
{
  sensor_msgs::msg::Image image;
  sensor_msgs::msg::CameraInfo info;
  std::array<float, 16> tf{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

  Pair()
  {
    image.header.stamp.sec = 2;
    image.header.frame_id = "optical_0";
    info.header = image.header;
    image.width = info.width = 1600;
    image.height = info.height = 900;
    image.encoding = "rgb8";
    image.step = 4800;
    image.data.resize(image.step * image.height);
    info.distortion_model = "plumb_bob";
    info.d.resize(5);
    info.k = {600, 0, 800, 0, 610, 450, 0, 0, 1};
    info.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    info.p = {600, 0, 800, 0, 0, 610, 450, 0, 0, 0, 1, 0};
  }
};

#ifdef METEOR_TEST_CDR
// Generated ROS message codecs only. No RMW, node, middleware participant, or model.
// This tests the integer wire boundary and the feature helpers, not a live callback.
template<class M>
typename M::ConstSharedPtr round_trip(const M & message)
{
  using namespace eprosima::fastcdr;
  using namespace nav_msgs::msg::typesupport_fastrtps_cpp;
  using namespace sensor_msgs::msg::typesupport_fastrtps_cpp;
  std::vector<char> bytes(4 + get_serialized_size(message, 0));
  FastBuffer storage(bytes.data(), bytes.size());
  Cdr writer(storage, Cdr::LITTLE_ENDIANNESS, CdrVersion::XCDRv1);
  writer.serialize_encapsulation();
  EXPECT_TRUE(cdr_serialize(message, writer));
  EXPECT_EQ(writer.get_serialized_data_length(), bytes.size());
  auto out = std::make_shared<M>();
  Cdr reader(storage);
  reader.read_encapsulation();
  EXPECT_TRUE(cdr_deserialize(reader, *out));
  EXPECT_EQ(reader.get_serialized_data_length(), bytes.size());
  EXPECT_EQ(out->header.stamp, message.header.stamp);
  return out;
}

int64_t wire_ns(const builtin_interfaces::msg::Time & t)
{
  EXPECT_TRUE(GatherCameraContract::valid_stamp(t));
  return t.sec * 1000000000LL + t.nanosec;
}

builtin_interfaces::msg::Time wire_stamp(int64_t ns)
{
  builtin_interfaces::msg::Time t;
  t.sec = static_cast<int32_t>(ns / 1000000000LL);
  t.nanosec = static_cast<uint32_t>(ns % 1000000000LL);
  return t;
}

TEST(GatherCameraContract, SerializedExposurePreservesNativeNanosecondsThroughHistory)
{
  using namespace autoware::meteor;
  using Image = sensor_msgs::msg::Image;
  using Info = sensor_msgs::msg::CameraInfo;
  std::array<float, 32> local{};
  for (const int64_t origin : {0LL, 1700000000000000000LL}) {
    const int64_t end = origin + 5999999999LL;  // end + 1 rolls over to the next second
    SCOPED_TRACE(origin);
    const Rig rig;
    auto contract = rig.contract();
    ExposureQueue<Image::ConstSharedPtr, Info::ConstSharedPtr> queue(8, 4);
    Pair p;
    for (size_t i = 0; i < 8; ++i) {
      p.image.header.stamp = wire_stamp(end);
      p.image.header.frame_id = rig.frames[i];
      p.info.header = p.image.header;
      const auto image = round_trip(p.image);
      const auto info = round_trip(p.info);
      queue.image(wire_ns(image->header.stamp), i, image);
      queue.info(wire_ns(info->header.stamp), i, info);
    }
    std::vector<EgoSample> samples;
    const auto push = [&](int64_t ns, double x, double v) {
      nav_msgs::msg::Odometry raw;
      raw.header.stamp = wire_stamp(ns);
      raw.header.frame_id = "map";
      raw.child_frame_id = "base_link";
      raw.pose.pose.position.x = x;
      raw.pose.pose.orientation.w = 1.;
      raw.twist.twist.linear.x = v;
      const auto m = round_trip(raw);
      const int64_t stamp = wire_ns(m->header.stamp);
      EXPECT_EQ(stamp, ns);
      const auto & pose = m->pose.pose;
      const auto & q = pose.orientation;
      const double yaw = tf2::getYaw(tf2::Quaternion(q.x, q.y, q.z, q.w));
      ASSERT_TRUE(append_native_odometry(samples, {
        stamp / 1e9, pose.position.x, pose.position.y, yaw,
        static_cast<float>(m->twist.twist.linear.x), stamp}));
    };
    // Oldest sample is exactly at the existing 1 us tolerance. Distinct samples 1 ns
    // after the -0.5 s and -0.4 s knots must not replace them or reset the history.
    for (int k = 9; k >= 2; --k) {
      push(end - 500000000LL * k + (k == 9 ? 1000 : 0), k == 9 ? 0. : 10. - k, 2.);
    }
    push(end - 500000000, 9., 2.);
    push(end - 499999999, 10., 2.);
    push(end - 400000000, 10., 2.);
    push(end - 399999999, 10., 3.);
    push(end, 12., 4.);
    push(end + 1, 99., 99.);
    ASSERT_EQ(samples.size(), 14U);
    ASSERT_TRUE(queue.can_take(samples.back().stamp_ns));
    const auto batch = queue.take();
    ASSERT_EQ(batch.stamp_ns, end);
    ASSERT_EQ(batch.missing, 0U);
    const auto past = native_history_at(samples, batch.stamp_ns);
    ASSERT_EQ(past.size(), 13U);
    contract.check_exposure(batch.stamp_ns, past.back().stamp_ns);
    for (size_t i = 0; i < 8; ++i) contract.check_camera(i, *batch.images[i], *batch.infos[i]);
    EXPECT_EQ(past.front().stamp_ns, end - 4499999000LL);
    EXPECT_EQ(past.back().stamp_ns, end);
    EXPECT_EQ(past.back().v, 4.);
    EXPECT_GE(past.back().t - past.front().t, 4.5 - 1e-6);
    const auto h = ego_history(past, 0.);
    EXPECT_FLOAT_EQ(h[0], .6f);
    EXPECT_FLOAT_EQ(h[29], -4.f / 3.f);
    EXPECT_FLOAT_EQ(causal_acc(past, 0.), 5.f);
    if (origin == 0) {
      local = h;
    } else {
      EXPECT_EQ(local, h);
    }

    push(end + 500000001, 0., 0.);  // exactly 0.5 s since the future sample
    EXPECT_EQ(samples.size(), 15U);
    push(end + 1000000002, 0., 0.);  // 0.5 s + 1 ns
    ASSERT_EQ(samples.size(), 1U);
    EXPECT_TRUE(native_history_at(samples, end).empty());
  }
}
#endif

TEST(GatherCameraContract, CorrectOrderedSequenceLeavesInputsUnchanged)
{
  Rig rig;
  auto c = rig.contract();
  Pair p;
  for (int t = 2; t <= 3; ++t) {
    c.check_exposure(t * 1000000000LL, t * 1000000000LL);
    for (size_t i = 0; i < 8; ++i) {
      p.image.header.frame_id = rig.frames[i];
      p.image.header.stamp.sec = t;
      p.info.header = p.image.header;
      p.tf[3] = static_cast<float>(i * 0.1);
      const auto cached = p.tf;
      const auto original = p.info;
      c.check_camera(i, p.image, p.info);
      c.check_transform(i, p.tf, t == 2 ? nullptr : &cached);
      EXPECT_EQ(p.info, original);
      EXPECT_EQ(p.tf, cached);
    }
  }
}

TEST(GatherCameraContract, RejectsMissingAndAliasedSlots)
{
  Rig rig;
  rig.images[2] = rig.images[0];
  EXPECT_THROW(rig.contract(), std::invalid_argument);
  rig = Rig{};
  rig.infos[7] = rig.images[1];
  EXPECT_THROW(rig.contract(), std::invalid_argument);
  rig = Rig{};
  rig.frames[4] = rig.frames[5];
  EXPECT_THROW(rig.contract(), std::invalid_argument);
  rig = Rig{};
  rig.extrinsics[15] = 0;
  EXPECT_THROW(rig.contract(), std::invalid_argument);
  rig = Rig{};
  rig.frames.pop_back();
  EXPECT_THROW(rig.contract(), std::invalid_argument);
}

TEST(GatherCameraContract, RejectsInvalidPinnedCalibration)
{
  Rig rig;
  rig.intrinsics[0] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(rig.contract(), std::invalid_argument);
  for (double value : {1.e200, 1.e-200}) {
    for (int pos : {0, 1}) {
      rig = Rig{};
      rig.intrinsics[pos] = value;
      EXPECT_THROW(rig.contract(), std::invalid_argument);
    }
  }
  rig = Rig{};
  rig.intrinsics[2] = 1600;
  EXPECT_THROW(rig.contract(), std::invalid_argument);
  rig = Rig{};
  rig.extrinsics[3] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(rig.contract(), std::invalid_argument);
  rig = Rig{};
  rig.extrinsics[0] = -1;  // reflected frame
  EXPECT_THROW(rig.contract(), std::invalid_argument);
  rig.extrinsics[0] = 0.5;
  EXPECT_THROW(rig.contract(), std::invalid_argument);
}

TEST(GatherCameraContract, RejectsInvalidWireStampsBeforeNormalization)
{
  builtin_interfaces::msg::Time t;
  EXPECT_FALSE(GatherCameraContract::valid_stamp(t));
  t.nanosec = 1;
  EXPECT_TRUE(GatherCameraContract::valid_stamp(t));
  t.sec = -1;
  EXPECT_FALSE(GatherCameraContract::valid_stamp(t));
  t.sec = 2;
  t.nanosec = 1000000000U;
  EXPECT_FALSE(GatherCameraContract::valid_stamp(t));
  t.nanosec = 999999999U;
  EXPECT_TRUE(GatherCameraContract::valid_stamp(t));
}

TEST(GatherCameraContract, RejectsUnmatchedNonpositiveAndRepeatedTimes)
{
  auto c = Rig{}.contract();
  Pair p;
  EXPECT_THROW(c.check_exposure(0, 0), std::runtime_error);
  EXPECT_THROW(c.check_exposure(2000000000, 2000000001), std::runtime_error);
  c.check_exposure(2000000000, 2000000000);
  EXPECT_THROW(c.check_exposure(2000000000, 2000000000), std::runtime_error);
  EXPECT_THROW(c.check_exposure(1999999999, 1999999999), std::runtime_error);
  p.info.header.stamp.nanosec = 1;
  EXPECT_THROW(c.check_camera(0, p.image, p.info), std::runtime_error);
  p.image.header = p.info.header;
  EXPECT_THROW(c.check_camera(0, p.image, p.info), std::runtime_error);
}

TEST(GatherCameraContract, RejectsRelabeledOrTruncatedImagePairs)
{
  auto c = Rig{}.contract();
  c.check_exposure(2000000000, 2000000000);
  Pair p;
  EXPECT_THROW(c.check_camera(1, p.image, p.info), std::runtime_error);
  p.image.header.frame_id = "optical_1";
  EXPECT_THROW(c.check_camera(0, p.image, p.info), std::runtime_error);
  p.image.header = p.info.header;
  p.image.width = p.info.width = 1152;
  EXPECT_THROW(c.check_camera(0, p.image, p.info), std::runtime_error);
  p.image.width = p.info.width = 1600;
  p.image.encoding = "bgr8";
  EXPECT_THROW(c.check_camera(0, p.image, p.info), std::runtime_error);
  p.image.encoding = "rgb8";
  p.image.step++;
  EXPECT_THROW(c.check_camera(0, p.image, p.info), std::runtime_error);
  p.image.step--;
  p.image.data.pop_back();
  EXPECT_THROW(c.check_camera(0, p.image, p.info), std::runtime_error);
}

TEST(GatherCameraContract, RejectsFirstMismatchAndLaterCameraInfoDrift)
{
  auto c = Rig{}.contract();
  c.check_exposure(2000000000, 2000000000);
  Pair p;
  const auto pristine = p.info;
  p.info.p[0] = p.info.k[0] = 601;
  EXPECT_THROW(c.check_camera(0, p.image, p.info), std::runtime_error);
  c.check_camera(0, p.image, pristine);
  p.image.header.stamp.sec = 3;
  c.check_exposure(3000000000LL, 3000000000LL);
  for (int field = 0; field < 6; ++field) {
    p.info = pristine;
    p.info.header = p.image.header;
    switch (field) {
      case 0: p.info.p[3] = 0.1; break;
      case 1: p.info.k[0] = std::numeric_limits<double>::quiet_NaN(); break;
      case 2: p.info.r[1] = 0.001; break;
      case 3: p.info.d[0] = 0.001; break;
      case 4: p.info.binning_x = 2; break;
      case 5: p.info.roi.width = 400; break;
    }
    EXPECT_THROW(c.check_camera(0, p.image, p.info), std::runtime_error);
  }
}

TEST(GatherCameraContract, RejectsDynamicZeroSingletonAndSecondSample)
{
  auto c = Rig{}.contract();
  geometry_msgs::msg::TransformStamped tf;
  tf.header.frame_id = "base_link";
  tf.child_frame_id = "optical_0";
  tf.transform.rotation.w = 1.;
  tf2::BufferCore fixed, dynamic;
  ASSERT_TRUE(fixed.setTransform(tf, "fixed", true));
  ASSERT_TRUE(dynamic.setTransform(tf, "dynamic", false));
  EXPECT_THROW(c.lookup_transform(fixed, 0), std::logic_error);
  c.check_exposure(3000000000LL, 3000000000LL);
  EXPECT_EQ(c.lookup_transform(fixed, 0).header.stamp.sec, 3);
  EXPECT_THROW(c.lookup_transform(dynamic, 0), tf2::TransformException);
  // Even a matching pose available exactly at the exposure must be rejected.
  tf.header.stamp.sec = 3;
  ASSERT_TRUE(dynamic.setTransform(tf, "dynamic", false));
  EXPECT_THROW(c.lookup_transform(dynamic, 0), std::runtime_error);
  tf.header.stamp.sec = 4;
  ASSERT_TRUE(dynamic.setTransform(tf, "dynamic", false));
  EXPECT_THROW(c.lookup_transform(dynamic, 0), std::runtime_error);
}

TEST(GatherCameraContract, RejectsChangedAndWrongTransform)
{
  auto c = Rig{}.contract();
  Pair p;
  const auto initial = p.tf;
  EXPECT_THROW(c.check_transform(2, initial, nullptr), std::runtime_error);
  p.tf[3] = 0.0000005f;
  EXPECT_NO_THROW(c.check_transform(0, p.tf, nullptr));
  EXPECT_THROW(c.check_transform(0, p.tf, &initial), std::runtime_error);
  p.tf[3] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(c.check_transform(0, p.tf, nullptr), std::runtime_error);
}
}  // namespace
