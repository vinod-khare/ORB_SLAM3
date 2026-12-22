#pragma once

#include "bow_type.h"

#include <optional>
#include <string>

namespace zenslam
{

struct feature_overrides
{
    std::string             detector;
    std::string             descriptor;
    std::string             matcher;
    std::optional<bow_type> bow_backend;
    std::optional<bool>     use_optical_flow;
};

} // namespace zenslam