#pragma once

#include "imu_types.h"
#include "orbslam3/frame_stereo.h"

#include <vector>

namespace orbslam3
{
class frame_stereo_inertial : public frame_stereo
{
  public:
    std::vector<zenslam::imu::point> imu;
};
} // namespace orbslam3
