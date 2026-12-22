/**
 * This file is part of ORB-SLAM3.
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez,
 * José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
 * Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza.
 *
 * ORB-SLAM3 is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later version.
 * ORB-SLAM3 is distributed WITHOUT ANY WARRANTY; without even the implied warranty
 * of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 * See <http://www.gnu.org/licenses/> for the GNU General Public License.
 */

#include "place_vocabulary.h"

#include "dbow2_vocabulary.h"
#include "dbow3_vocabulary.h"
#include "fbow_vocabulary.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>

#include <spdlog/spdlog.h>

namespace zenslam
{

place_vocabulary::place_vocabulary(const std::string &filename, bow_type type) : _filename(filename) { set_backend(type); }

place_vocabulary::~place_vocabulary() = default;

void place_vocabulary::set_backend(bow_type type)
{
    if (type != bow_type::dbow2 && type != bow_type::dbow3 && type != bow_type::fbow)
    {
        throw std::invalid_argument("Invalid bow_type");
    }

    const std::unique_lock lock(_mutex);

    if (_bow_type == type)
    {
        return;
    }

    if (type == bow_type::dbow2)
    {
        auto vocabulary = std::make_unique<dbow2_vocabulary>(_filename);
        _dbow2          = std::move(vocabulary);
        _dbow3.reset();
        _fbow.reset();
    }
    else if (type == bow_type::dbow3)
    {
        auto vocabulary = std::make_unique<dbow3_vocabulary>(_filename);
        _dbow3          = std::move(vocabulary);
        _dbow2.reset();
        _fbow.reset();
    }
    else
    {
        auto vocabulary = std::make_unique<fbow_vocabulary>(_filename);
        _fbow           = std::move(vocabulary);
        _dbow2.reset();
        _dbow3.reset();
    }

    _bow_type = type;

    spdlog::info("Place recognition: {}", bow_type_name(type));
}

bow_type place_vocabulary::backend() const
{
    const std::shared_lock lock(_mutex);
    return _bow_type.value();
}

unsigned int place_vocabulary::size() const
{
    const std::shared_lock lock(_mutex);
    return *_bow_type == bow_type::dbow2 ? _dbow2->size() : *_bow_type == bow_type::dbow3 ? _dbow3->size() : _fbow->size();
}

int place_vocabulary::descriptor_type() const
{
    const std::shared_lock lock(_mutex);
    return *_bow_type == bow_type::dbow2 ? _dbow2->descriptor_type() : *_bow_type == bow_type::dbow3 ? _dbow3->descriptor_type() : _fbow->descriptor_type();
}

int place_vocabulary::descriptor_size() const
{
    const std::shared_lock lock(_mutex);
    return *_bow_type == bow_type::dbow2 ? _dbow2->descriptor_size() : *_bow_type == bow_type::dbow3 ? _dbow3->descriptor_size() : _fbow->descriptor_size();
}

void place_vocabulary::transform(const std::vector<cv::Mat> &features, DBoW2::BowVector &bow, DBoW2::FeatureVector &nodes, int levels_up) const
{
    const std::shared_lock lock(_mutex);
    const auto             expected_type = *_bow_type == bow_type::dbow2 ? _dbow2->descriptor_type() : *_bow_type == bow_type::dbow3 ? _dbow3->descriptor_type() : _fbow->descriptor_type();
    const auto             expected_size = *_bow_type == bow_type::dbow2 ? _dbow2->descriptor_size() : *_bow_type == bow_type::dbow3 ? _dbow3->descriptor_size() : _fbow->descriptor_size();
    const auto             depth         = *_bow_type == bow_type::dbow2 ? _dbow2->getDepthLevels() : *_bow_type == bow_type::dbow3 ? _dbow3->parameters()[1] : _fbow->depth();
    // Keep matching nodes below the root for vocabularies shallower than ORB's six levels.
    levels_up = std::min(levels_up, std::max(0, depth - 2));
    bow.clear();
    nodes.clear();
    for (const auto &feature : features)
    {
        if (feature.rows != 1 || feature.type() != expected_type || feature.cols != expected_size)
        {
            throw std::invalid_argument("Feature descriptor does not match the loaded vocabulary type and size");
        }
    }

    if (*_bow_type == bow_type::dbow2)
    {
        _dbow2->transform(features, bow, nodes, levels_up);
    }
    else if (*_bow_type == bow_type::dbow3)
    {
        _dbow3->transform(features, bow, nodes, levels_up);
    }
    else
    {
        _fbow->transform(features, bow, nodes, levels_up);
    }
}

double place_vocabulary::score(const DBoW2::BowVector &left, const DBoW2::BowVector &right) const
{
    const std::shared_lock lock(_mutex);
    return *_bow_type == bow_type::dbow2 ? _dbow2->score(left, right) : *_bow_type == bow_type::dbow3 ? _dbow3->score(left, right) : _fbow->score(left, right);
}
} // namespace zenslam
