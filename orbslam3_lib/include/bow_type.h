#pragma once

#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>

namespace zenslam
{

enum class bow_type
{
    dbow2 = 0,
    dbow3 = 1,
    fbow  = 2
};

inline bow_type bow_type_from_string(const std::string &value)
{
    auto normalized = value;
    for (auto &character : normalized)
    {
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    }

    if (normalized == "dbow2")
    {
        return bow_type::dbow2;
    }
    if (normalized == "dbow3")
    {
        return bow_type::dbow3;
    }
    if (normalized == "fbow")
    {
        return bow_type::fbow;
    }
    throw std::invalid_argument("bow_type must be dbow2, dbow3 or fbow");
}

inline std::string_view bow_type_name(bow_type type)
{
    switch (type)
    {
    case bow_type::dbow2:
        return "dbow2";
    case bow_type::dbow3:
        return "dbow3";
    case bow_type::fbow:
        return "fbow";
    }
    throw std::invalid_argument("Invalid bow_type");
}

} // namespace zenslam
