#ifndef AUTOWARE__METEOR__GATHER_IMAGE_PACK_HPP_
#define AUTOWARE__METEOR__GATHER_IMAGE_PACK_HPP_

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cstddef>
#include <cstdint>

namespace autoware::meteor
{

inline void pack_rgb8_chw(const cv::Mat & src, int width, int height, uint8_t * output)
{
  cv::Mat rgb = src;
  if (src.cols != width || src.rows != height) {
    // Match the training loader: area downsampling, cubic upsampling.
    const bool shrink = src.cols > width;
    cv::resize(src, rgb, cv::Size(width, height), 0, 0, shrink ? cv::INTER_AREA : cv::INTER_CUBIC);
  }
  const auto plane = static_cast<size_t>(height) * width;
  cv::Mat channels[3] = {
    cv::Mat(height, width, CV_8UC1, output),
    cv::Mat(height, width, CV_8UC1, output + plane),
    cv::Mat(height, width, CV_8UC1, output + 2 * plane)};
  cv::split(rgb, channels);
}

}  // namespace autoware::meteor

#endif  // AUTOWARE__METEOR__GATHER_IMAGE_PACK_HPP_
