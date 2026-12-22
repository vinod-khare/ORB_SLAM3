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

#pragma once

#include "frame.h"
#include "key_frame.h"
#include "map.h"
#include "place_vocabulary.h"

#include <functional>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace zenslam
{

class key_frame;
class frame;
class map;

class key_frame_database
{
  public:
    key_frame_database(const place_vocabulary &voc);

    void add(key_frame &candidate);

    void erase(key_frame &candidate);

    void clear();
    void clear_map(const map &target_map);

    // Loop Detection(DEPRECATED)
    std::vector<std::reference_wrapper<key_frame>> detect_loop_candidates(key_frame &query_key_frame, float min_score);

    // Loop and Merge Detection
    void detect_candidates(key_frame &query_key_frame, float min_score,
                           vector<std::reference_wrapper<key_frame>> &loop_candidates,
                           vector<std::reference_wrapper<key_frame>> &merge_candidates);
    void detect_best_candidates(key_frame &query_key_frame, vector<std::reference_wrapper<key_frame>> &loop_candidates,
                                vector<std::reference_wrapper<key_frame>> &merge_candidates, int min_words);
    void detect_n_best_candidates(key_frame &query_key_frame, vector<std::reference_wrapper<key_frame>> &loop_candidates,
                                  vector<std::reference_wrapper<key_frame>> &merge_candidates, int num_candidates);

    // Relocalization
    std::vector<std::reference_wrapper<key_frame>> detect_relocalization_candidates(frame &query_frame, map &target_map);

  protected:
    // Associated vocabulary
    const place_vocabulary &vocabulary;

    // Inverted file
    std::unordered_map<unsigned int, list<key_frame *>> inverted_file;

    // Mutex
    std::mutex database_mutex;
};

} // namespace zenslam

