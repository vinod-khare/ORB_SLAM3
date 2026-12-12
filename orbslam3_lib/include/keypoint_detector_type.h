#pragma once

namespace zenslam
{

enum class keypoint_detector_type
{
    fast,
    agast,
    gftt,
    orb,
    brisk,
    sift,
    akaze,
    star,
    harris_laplace,
    msd,
    tbmr,
    surf
};

} // namespace zenslam