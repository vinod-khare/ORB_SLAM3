#pragma once

#include <optional>
#include <string>

namespace zenslam
{

struct feature_overrides
{
    std::string         detector;
    std::string         descriptor;
    std::string         matcher;
    std::optional<int>  dbow_version;
    std::optional<bool> use_optical_flow;
};

} // namespace zenslam