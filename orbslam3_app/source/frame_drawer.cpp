/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
 * Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
 *
 * ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
 * License as published by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
 * the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with ORB-SLAM3.
 * If not, see <http://www.gnu.org/licenses/>.
 */

#include "frame_drawer.h"

#include "atlas.h"
#include "map_point.h"
#include "tracking.h"

#include <iomanip>
#include <mutex>

#include <opencv2/features2d.hpp>

namespace zenslam
{

frame_drawer::frame_drawer(atlas &atlas) : _both(false), _atlas(atlas)
{
    auto initial_frame               = std::make_shared<frame>();
    initial_frame->color_image       = cv::Mat(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    initial_frame->color_image_right = initial_frame->color_image.clone();
    _current_frame                   = std::move(initial_frame);
    _state                           = tracking::SYSTEM_NOT_READY;
}

cv::Mat frame_drawer::draw_frame(float image_scale)
{
    _update_requested = true;
    cv::Mat                                im;
    std::shared_ptr<const frame>           frame;
    vector<keypoint>                       vIniKeys;
    vector<int>                            vMatches;
    vector<pair<cv::Point2f, cv::Point2f>> vTracks;
    int                                    state;

    cv::Scalar standardColor(0, 255, 0);
    cv::Scalar odometryColor(255, 0, 0);

    // Copy variables within scoped mutex
    {
        unique_lock<mutex> lock(_mutex);
        state = _state;
        frame = _current_frame;
        if (_state == tracking::SYSTEM_NOT_READY)
        {
            _state = tracking::NO_IMAGES_YET;
        }

        if (_state == tracking::NOT_INITIALIZED)
        {
            vIniKeys = _initial_keys;
            vMatches = _initial_matches;
            vTracks  = _tracks;
        }
    }
    const auto &current_keys = frame->keypoints;
    im                       = frame->color_image.clone();

    if (image_scale != 1.f)
    {
        int imWidth  = im.cols / image_scale;
        int imHeight = im.rows / image_scale;
        cv::resize(im, im, cv::Size(imWidth, imHeight));
    }

    if (im.channels() < 3) // this should be always true
    {
        cvtColor(im, im, cv::COLOR_GRAY2BGR);
    }

    // Draw
    if (state == tracking::NOT_INITIALIZED)
    {
        for (unsigned int i = 0; i < vMatches.size(); i++)
        {
            if (vMatches[i] >= 0)
            {
                cv::Point2f pt1, pt2;
                if (image_scale != 1.f)
                {
                    pt1 = vIniKeys[i].pt / image_scale;
                    pt2 = current_keys[vMatches[i]].pt / image_scale;
                }
                else
                {
                    pt1 = vIniKeys[i].pt;
                    pt2 = current_keys[vMatches[i]].pt;
                }
                cv::line(im, pt1, pt2, standardColor);
            }
        }
        for (auto it = vTracks.begin(); it != vTracks.end(); it++)
        {
            cv::Point2f pt1, pt2;
            if (image_scale != 1.f)
            {
                pt1 = (*it).first / image_scale;
                pt2 = (*it).second / image_scale;
            }
            else
            {
                pt1 = (*it).first;
                pt2 = (*it).second;
            }
            cv::line(im, pt1, pt2, standardColor, 5);
        }
    }
    else if (state == tracking::OK) // TRACKING
    {
        _tracked_count          = 0;
        _tracked_odometry_count = 0;
        vector<cv::KeyPoint> map_keys, vo_keys;
        int                  n = current_keys.size();
        for (auto i = 0; i < n; i++)
        {
            auto *map_point = frame->map_points[i];
            if (map_point && !frame->outliers[i])
            {
                cv::KeyPoint key  = current_keys[i];
                key.pt           /= image_scale;
                key.size         /= image_scale;

                // This is a match to a map_point in the map
                if (map_point->get_observation_count() > 0)
                {
                    map_keys.push_back(key);
                    _tracked_count++;
                }
                else // This is match to a "visual odometry" map_point created in the last frame
                {
                    vo_keys.push_back(key);
                    _tracked_odometry_count++;
                }
            }
        }
        const auto flags = cv::DrawMatchesFlags::DRAW_OVER_OUTIMG | cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS;
        cv::drawKeypoints(im, map_keys, im, standardColor, flags);
        cv::drawKeypoints(im, vo_keys, im, odometryColor, flags);
    }

    cv::Mat imWithInfo;
    draw_text_info(im, state, imWithInfo);

    return imWithInfo;
}

cv::Mat frame_drawer::draw_right_frame(float image_scale)
{
    _update_requested = true;
    cv::Mat                      im;
    std::shared_ptr<const frame> frame;
    vector<keypoint>             vIniKeys;
    vector<int>                  vMatches;
    int                          state;

    // Copy variables within scoped mutex
    {
        unique_lock<mutex> lock(_mutex);
        state = _state;
        frame = _current_frame;
        if (_state == tracking::SYSTEM_NOT_READY)
        {
            _state = tracking::NO_IMAGES_YET;
        }

        if (_state == tracking::NOT_INITIALIZED)
        {
            vIniKeys = _initial_keys;
            vMatches = _initial_matches;
        }
    } // destroy scoped mutex -> release mutex
    const auto &current_keys   = frame->right_keypoints;
    const auto  left_key_count = frame->keypoints.size();
    im                         = frame->color_image_right.clone();

    if (image_scale != 1.f)
    {
        int imWidth  = im.cols / image_scale;
        int imHeight = im.rows / image_scale;
        cv::resize(im, im, cv::Size(imWidth, imHeight));
    }

    if (im.channels() < 3) // this should be always true
    {
        cvtColor(im, im, cv::COLOR_GRAY2BGR);
    }

    // Draw
    if (state == tracking::NOT_INITIALIZED) // INITIALIZING
    {
        for (unsigned int i = 0; i < vMatches.size(); i++)
        {
            if (vMatches[i] >= 0)
            {
                cv::Point2f pt1, pt2;
                if (image_scale != 1.f)
                {
                    pt1 = vIniKeys[i].pt / image_scale;
                    pt2 = current_keys[vMatches[i]].pt / image_scale;
                }
                else
                {
                    pt1 = vIniKeys[i].pt;
                    pt2 = current_keys[vMatches[i]].pt;
                }

                cv::line(im, pt1, pt2, cv::Scalar(0, 255, 0));
            }
        }
    }
    else if (state == tracking::OK) // TRACKING
    {
        _tracked_count          = 0;
        _tracked_odometry_count = 0;
        vector<cv::KeyPoint> map_keys, vo_keys;

        for (std::size_t i = 0; i < current_keys.size(); i++)
        {
            const auto index     = i + left_key_count;
            auto      *map_point = frame->map_points[index];
            if (map_point && !frame->outliers[index])
            {
                cv::KeyPoint key  = current_keys[i];
                key.pt           /= image_scale;
                key.size         /= image_scale;

                // This is a match to a map_point in the map
                if (map_point->get_observation_count() > 0)
                {
                    map_keys.push_back(key);
                    _tracked_count++;
                }
                else // This is match to a "visual odometry" map_point created in the last frame
                {
                    vo_keys.push_back(key);
                    _tracked_odometry_count++;
                }
            }
        }
        const auto flags = cv::DrawMatchesFlags::DRAW_OVER_OUTIMG | cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS;
        cv::drawKeypoints(im, map_keys, im, cv::Scalar(0, 255, 0), flags);
        cv::drawKeypoints(im, vo_keys, im, cv::Scalar(255, 0, 0), flags);
    }

    cv::Mat imWithInfo;
    draw_text_info(im, state, imWithInfo);

    return imWithInfo;
}

void frame_drawer::draw_text_info(cv::Mat &image, int state, cv::Mat &image_with_info) const
{
    stringstream s;
    if (state == tracking::NO_IMAGES_YET)
    {
        s << " WAITING FOR IMAGES";
    }
    else if (state == tracking::NOT_INITIALIZED)
    {
        s << " TRYING TO INITIALIZE ";
    }
    else if (state == tracking::OK)
    {
        if (!_localization_only)
        {
            s << "SLAM MODE |  ";
        }
        else
        {
            s << "LOCALIZATION | ";
        }
        auto nMaps = _atlas.count_maps();
        int nKFs  = _atlas.key_frames_in_map();
        int nMPs  = _atlas.map_points_in_map();
        s << "Maps: " << nMaps << ", KFs: " << nKFs << ", MPs: " << nMPs << ", Matches: " << _tracked_count;
        if (_tracked_odometry_count > 0)
        {
            s << ", + VO matches: " << _tracked_odometry_count;
        }
    }
    else if (state == tracking::LOST)
    {
        s << " TRACK LOST. TRYING TO RELOCALIZE ";
    }
    else if (state == tracking::SYSTEM_NOT_READY)
    {
        s << " LOADING ORB VOCABULARY. PLEASE WAIT...";
    }

    stringstream s_fps;
    if (state != tracking::SYSTEM_NOT_READY && state != tracking::NO_IMAGES_YET)
    {
        s_fps << std::fixed << std::setprecision(1) << get_tracking_fps() << " FPS";
    }

    auto baseline = 0;
    auto textSize = cv::getTextSize(s.str(), cv::FONT_HERSHEY_PLAIN, 1, 1, &baseline);

    const auto lineHeight   = textSize.height + 10;
    const auto nLines       = s_fps.str().empty() ? 1 : 2;
    const auto bannerHeight = nLines * lineHeight;

    image_with_info = cv::Mat(image.rows + bannerHeight, image.cols, image.type());
    image.copyTo(image_with_info.rowRange(0, image.rows).colRange(0, image.cols));
    image_with_info.rowRange(image.rows, image_with_info.rows) = cv::Mat::zeros(bannerHeight, image.cols, image.type());
    cv::putText(image_with_info, s.str(), cv::Point(5, image.rows + lineHeight - 5), cv::FONT_HERSHEY_PLAIN, 1, cv::Scalar(255, 255, 255), 1, 8);
    if (nLines == 2)
    {
        cv::putText(image_with_info, s_fps.str(), cv::Point(5, image.rows + 2 * lineHeight - 5), cv::FONT_HERSHEY_PLAIN, 1, cv::Scalar(255, 255, 255), 1, 8);
    }
}

float frame_drawer::get_tracking_fps() const { return _tracking_fps.load(); }

void frame_drawer::update_tracking_fps()
{
    const auto now = std::chrono::steady_clock::now();

    if (_has_last_frame_time)
    {
        const auto dt = std::chrono::duration<float>(now - _last_frame_time).count();
        if (dt > 0.f)
        {
            const auto instant_fps = 1.f / dt;
            // Exponential smoothing to keep the displayed value readable.
            constexpr auto alpha        = 0.1f;
            const auto previous_fps = _tracking_fps.load();
            _tracking_fps            = previous_fps > 0.f ? alpha * instant_fps + (1.f - alpha) * previous_fps : instant_fps;
        }
    }
    _last_frame_time     = now;
    _has_last_frame_time = true;
}

bool frame_drawer::update(tracking &tracker)
{
    update_tracking_fps();

    const unique_lock<mutex> lock(_mutex, std::try_to_lock);
    if (!lock.owns_lock() || !_update_requested.exchange(false))
    {
        return false;
    }
    _current_frame = std::make_shared<frame>(tracker.current_frame);

    _localization_only = tracker.only_tracking;

    if (tracker.last_processed_state == tracking::NOT_INITIALIZED)
    {
        _initial_keys    = tracker.initial_frame.keypoints;
        _initial_matches = tracker.initial_matches;
    }
    _state = static_cast<int>(tracker.last_processed_state);
    return true;
}

} // namespace zenslam
