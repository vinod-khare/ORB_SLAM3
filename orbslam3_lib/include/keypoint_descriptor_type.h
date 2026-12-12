#pragma once

namespace zenslam
{

enum class keypoint_descriptor_type
{
    orb,
    sift,
    brisk,
    brief,
    freak,
    latch,
    beblid,
    teblid,
    daisy,
    vgg,
    boostdesc,
    surf
};

} // namespace zenslam