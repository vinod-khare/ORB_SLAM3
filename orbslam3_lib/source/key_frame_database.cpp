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

#include "key_frame_database.h"

#include "key_frame.h"

#include <mutex>
#include <utility>

#include <DBoW2/BowVector.h>

using namespace std;

namespace zenslam
{

key_frame_database::key_frame_database(const place_vocabulary &voc) : vocabulary(voc) {}

void key_frame_database::add(key_frame &candidate)
{
    unique_lock<mutex> lock(database_mutex);

    for (DBoW2::BowVector::const_iterator vit = candidate.bow_vector.begin(), vend = candidate.bow_vector.end(); vit != vend; vit++)
    {
        inverted_file[vit->first].push_back(&candidate);
    }
}

void key_frame_database::erase(key_frame &candidate)
{
    unique_lock<mutex> lock(database_mutex);

    // Erase elements in the Inverse File for the entry
    for (DBoW2::BowVector::const_iterator vit = candidate.bow_vector.begin(), vend = candidate.bow_vector.end(); vit != vend; vit++)
    {
        // List of keyframes that share the word
        auto& lKFs = inverted_file[vit->first];

        for (auto lit = lKFs.begin(), lend = lKFs.end(); lit != lend; lit++)
        {
            if (&candidate == *lit)
            {
                lKFs.erase(lit);
                break;
            }
        }
    }
}

void key_frame_database::clear()
{
    unique_lock<mutex> lock(database_mutex);
    inverted_file.clear();
}

void key_frame_database::clear_map(const map &target_map)
{
    unique_lock<mutex> lock(database_mutex);

    // Erase elements in the Inverse File for the entry
    for (auto vit = inverted_file.begin(), vend = inverted_file.end(); vit != vend; vit++)
    {
        // List of keyframes that share the word
        auto &lKFs = vit->second;

        for (auto lit = lKFs.begin(), lend = lKFs.end(); lit != lend;)
        {
            const auto pKFi = *lit;
            if (&target_map == pKFi->get_map())
            {
                lit = lKFs.erase(lit);
                // Dont delete the KF because the class Map clean all the KF when it is destroyed
            }
            else
            {
                ++lit;
            }
        }
    }
}

vector<reference_wrapper<key_frame>> key_frame_database::detect_loop_candidates(key_frame &query_key_frame, float min_score)
{
    auto connected_key_frames = query_key_frame.get_connected_key_frames();
    list<key_frame *> lKFsSharingWords;

    // Search all keyframes that share a word with current keyframes
    // Discard keyframes connected to the query keyframe
    {
        unique_lock<mutex> lock(database_mutex);

        for (DBoW2::BowVector::const_iterator vit = query_key_frame.bow_vector.begin(), vend = query_key_frame.bow_vector.end(); vit != vend; vit++)
        {
            auto& lKFs = inverted_file[vit->first];

            for (auto lit = lKFs.begin(), lend = lKFs.end(); lit != lend; lit++)
            {
                auto pKFi = *lit;
                if (pKFi->get_map() == query_key_frame.get_map()) // For consider a loop candidate it a candidate it must be in the same map
                {
                    if (pKFi->loop_query_id != query_key_frame.id)
                    {
                        pKFi->loop_common_words = 0;
                        if (!connected_key_frames.count(pKFi))
                        {
                            pKFi->loop_query_id = query_key_frame.id;
                            lKFsSharingWords.push_back(pKFi);
                        }
                    }
                    pKFi->loop_common_words++;
                }
            }
        }
    }

    if (lKFsSharingWords.empty())
    {
        return {};
    }

    list<pair<float, key_frame *>> lScoreAndMatch;

    // Only compare against those keyframes that share enough words
    auto maxCommonWords = 0;
    for (auto lit = lKFsSharingWords.begin(), lend = lKFsSharingWords.end(); lit != lend; lit++)
    {
        if ((*lit)->loop_common_words > maxCommonWords)
        {
            maxCommonWords = (*lit)->loop_common_words;
        }
    }

    int minCommonWords = maxCommonWords * 0.8f;

    auto nscores = 0;

    // Compute similarity score. Retain the matches whose score is higher than minScore
    for (auto lit = lKFsSharingWords.begin(), lend = lKFsSharingWords.end(); lit != lend; lit++)
    {
        auto pKFi = *lit;

        if (pKFi->loop_common_words > minCommonWords)
        {
            nscores++;

            float si = vocabulary.score(query_key_frame.bow_vector, pKFi->bow_vector);

            pKFi->loop_score = si;
            if (si >= min_score)
            {
                lScoreAndMatch.push_back(make_pair(si, pKFi));
            }
        }
    }

    if (lScoreAndMatch.empty())
    {
        return {};
    }

    list<pair<float, key_frame *>> lAccScoreAndMatch;
    auto bestAccScore = min_score;

    // Lets now accumulate score by covisibility
    for (auto it = lScoreAndMatch.begin(), itend = lScoreAndMatch.end(); it != itend; it++)
    {
        auto pKFi     = it->second;
        auto vpNeighs = pKFi->get_best_covisibility_key_frames(10);

        auto bestScore = it->first;
        auto accScore  = it->first;
        auto pBestKF   = pKFi;
        for (auto vit = vpNeighs.begin(), vend = vpNeighs.end(); vit != vend; vit++)
        {
            auto pKF2 = *vit;
            if (pKF2->loop_query_id == query_key_frame.id && pKF2->loop_common_words > minCommonWords)
            {
                accScore += pKF2->loop_score;
                if (pKF2->loop_score > bestScore)
                {
                    pBestKF   = pKF2;
                    bestScore = pKF2->loop_score;
                }
            }
        }

        lAccScoreAndMatch.push_back(make_pair(accScore, pBestKF));
        if (accScore > bestAccScore)
        {
            bestAccScore = accScore;
        }
    }

    // Return all those keyframes with a score higher than 0.75*bestScore
    auto min_score_to_retain = 0.75f * bestAccScore;

    set<key_frame *>    spAlreadyAddedKF;
    vector<reference_wrapper<key_frame>> loop_candidates;
    loop_candidates.reserve(lAccScoreAndMatch.size());

    for (auto it = lAccScoreAndMatch.begin(), itend = lAccScoreAndMatch.end(); it != itend; it++)
    {
        if (it->first > min_score_to_retain)
        {
            auto pKFi = it->second;
            if (!spAlreadyAddedKF.count(pKFi))
            {
                loop_candidates.push_back(std::ref(*pKFi));
                spAlreadyAddedKF.insert(pKFi);
            }
        }
    }

    return loop_candidates;
}

void key_frame_database::detect_candidates(key_frame &query_key_frame, float min_score,
                                           vector<reference_wrapper<key_frame>> &loop_candidates,
                                           vector<reference_wrapper<key_frame>> &merge_candidates)
{
    auto connected_key_frames = query_key_frame.get_connected_key_frames();
    list<key_frame *> lKFsSharingWordsLoop, lKFsSharingWordsMerge;

    // Search all keyframes that share a word with current keyframes
    // Discard keyframes connected to the query keyframe
    {
        unique_lock<mutex> lock(database_mutex);

        for (DBoW2::BowVector::const_iterator vit = query_key_frame.bow_vector.begin(), vend = query_key_frame.bow_vector.end(); vit != vend; vit++)
        {
            auto& lKFs = inverted_file[vit->first];

            for (auto lit = lKFs.begin(), lend = lKFs.end(); lit != lend; lit++)
            {
                auto pKFi = *lit;
                if (pKFi->get_map() == query_key_frame.get_map()) // For consider a loop candidate it a candidate it must be in the same map
                {
                    if (pKFi->loop_query_id != query_key_frame.id)
                    {
                        pKFi->loop_common_words = 0;
                        if (!connected_key_frames.count(pKFi))
                        {
                            pKFi->loop_query_id = query_key_frame.id;
                            lKFsSharingWordsLoop.push_back(pKFi);
                        }
                    }
                    pKFi->loop_common_words++;
                }
                else if (!pKFi->get_map()->is_bad())
                {
                    if (pKFi->merge_query_id != query_key_frame.id)
                    {
                        pKFi->merge_words = 0;
                        if (!connected_key_frames.count(pKFi))
                        {
                            pKFi->merge_query_id = query_key_frame.id;
                            lKFsSharingWordsMerge.push_back(pKFi);
                        }
                    }
                    pKFi->merge_words++;
                }
            }
        }
    }

    if (lKFsSharingWordsLoop.empty() && lKFsSharingWordsMerge.empty())
    {
        return;
    }

    if (!lKFsSharingWordsLoop.empty())
    {
        list<pair<float, key_frame *>> lScoreAndMatch;

        // Only compare against those keyframes that share enough words
        auto maxCommonWords = 0;
        for (auto lit = lKFsSharingWordsLoop.begin(), lend = lKFsSharingWordsLoop.end(); lit != lend; lit++)
        {
            if ((*lit)->loop_common_words > maxCommonWords)
            {
                maxCommonWords = (*lit)->loop_common_words;
            }
        }

        int minCommonWords = maxCommonWords * 0.8f;

        auto nscores = 0;

        // Compute similarity score. Retain the matches whose score is higher than minScore
        for (auto lit = lKFsSharingWordsLoop.begin(), lend = lKFsSharingWordsLoop.end(); lit != lend; lit++)
        {
            auto pKFi = *lit;

            if (pKFi->loop_common_words > minCommonWords)
            {
                nscores++;

                float si = vocabulary.score(query_key_frame.bow_vector, pKFi->bow_vector);

                pKFi->loop_score = si;
                if (si >= min_score)
                {
                    lScoreAndMatch.push_back(make_pair(si, pKFi));
                }
            }
        }

        if (!lScoreAndMatch.empty())
        {
            list<pair<float, key_frame *>> lAccScoreAndMatch;
            auto bestAccScore = min_score;

            // Lets now accumulate score by covisibility
            for (auto it = lScoreAndMatch.begin(), itend = lScoreAndMatch.end(); it != itend; it++)
            {
                auto pKFi     = it->second;
                auto vpNeighs = pKFi->get_best_covisibility_key_frames(10);

                auto bestScore = it->first;
                auto accScore  = it->first;
                auto pBestKF   = pKFi;
                for (auto vit = vpNeighs.begin(), vend = vpNeighs.end(); vit != vend; vit++)
                {
                    auto pKF2 = *vit;
                    if (pKF2->loop_query_id == query_key_frame.id && pKF2->loop_common_words > minCommonWords)
                    {
                        accScore += pKF2->loop_score;
                        if (pKF2->loop_score > bestScore)
                        {
                            pBestKF   = pKF2;
                            bestScore = pKF2->loop_score;
                        }
                    }
                }

                lAccScoreAndMatch.push_back(make_pair(accScore, pBestKF));
                if (accScore > bestAccScore)
                {
                    bestAccScore = accScore;
                }
            }

            // Return all those keyframes with a score higher than 0.75*bestScore
            auto minScoreToRetain = 0.75f * bestAccScore;

            set<key_frame *> spAlreadyAddedKF;
            loop_candidates.reserve(lAccScoreAndMatch.size());

            for (auto it = lAccScoreAndMatch.begin(), itend = lAccScoreAndMatch.end(); it != itend; it++)
            {
                if (it->first > minScoreToRetain)
                {
                    auto pKFi = it->second;
                    if (!spAlreadyAddedKF.count(pKFi))
                    {
                        loop_candidates.push_back(std::ref(*pKFi));
                        spAlreadyAddedKF.insert(pKFi);
                    }
                }
            }
        }
    }

    if (!lKFsSharingWordsMerge.empty())
    {
        list<pair<float, key_frame *>> lScoreAndMatch;

        // Only compare against those keyframes that share enough words
        auto maxCommonWords = 0;
        for (auto lit = lKFsSharingWordsMerge.begin(), lend = lKFsSharingWordsMerge.end(); lit != lend; lit++)
        {
            if ((*lit)->merge_words > maxCommonWords)
            {
                maxCommonWords = (*lit)->merge_words;
            }
        }

        int minCommonWords = maxCommonWords * 0.8f;

        auto nscores = 0;

        // Compute similarity score. Retain the matches whose score is higher than minScore
        for (auto lit = lKFsSharingWordsMerge.begin(), lend = lKFsSharingWordsMerge.end(); lit != lend; lit++)
        {
            auto pKFi = *lit;

            if (pKFi->merge_words > minCommonWords)
            {
                nscores++;

                float si = vocabulary.score(query_key_frame.bow_vector, pKFi->bow_vector);

                pKFi->merge_score = si;
                if (si >= min_score)
                {
                    lScoreAndMatch.push_back(make_pair(si, pKFi));
                }
            }
        }

        if (!lScoreAndMatch.empty())
        {
            list<pair<float, key_frame *>> lAccScoreAndMatch;
            auto bestAccScore = min_score;

            // Lets now accumulate score by covisibility
            for (auto it = lScoreAndMatch.begin(), itend = lScoreAndMatch.end(); it != itend; it++)
            {
                auto pKFi     = it->second;
                auto vpNeighs = pKFi->get_best_covisibility_key_frames(10);

                auto bestScore = it->first;
                auto accScore  = it->first;
                auto pBestKF   = pKFi;
                for (auto vit = vpNeighs.begin(), vend = vpNeighs.end(); vit != vend; vit++)
                {
                    auto pKF2 = *vit;
                    if (pKF2->merge_query_id == query_key_frame.id && pKF2->merge_words > minCommonWords)
                    {
                        accScore += pKF2->merge_score;
                        if (pKF2->merge_score > bestScore)
                        {
                            pBestKF   = pKF2;
                            bestScore = pKF2->merge_score;
                        }
                    }
                }

                lAccScoreAndMatch.push_back(make_pair(accScore, pBestKF));
                if (accScore > bestAccScore)
                {
                    bestAccScore = accScore;
                }
            }

            // Return all those keyframes with a score higher than 0.75*bestScore
            auto minScoreToRetain = 0.75f * bestAccScore;

            set<key_frame *> spAlreadyAddedKF;
            merge_candidates.reserve(lAccScoreAndMatch.size());

            for (auto it = lAccScoreAndMatch.begin(), itend = lAccScoreAndMatch.end(); it != itend; it++)
            {
                if (it->first > minScoreToRetain)
                {
                    auto pKFi = it->second;
                    if (!spAlreadyAddedKF.count(pKFi))
                    {
                        merge_candidates.push_back(std::ref(*pKFi));
                        spAlreadyAddedKF.insert(pKFi);
                    }
                }
            }
        }
    }

    for (DBoW2::BowVector::const_iterator vit = query_key_frame.bow_vector.begin(), vend = query_key_frame.bow_vector.end(); vit != vend; vit++)
    {
        auto& lKFs = inverted_file[vit->first];

        for (auto lit = lKFs.begin(), lend = lKFs.end(); lit != lend; lit++)
        {
            auto pKFi     = *lit;
            pKFi->loop_query_id  = -1;
            pKFi->merge_query_id = -1;
        }
    }
}

void key_frame_database::detect_best_candidates(key_frame &query_key_frame, vector<reference_wrapper<key_frame>> &loop_candidates,
                                                 vector<reference_wrapper<key_frame>> &merge_candidates, int min_words)
{
    list<key_frame *> lKFsSharingWords;
    set<key_frame *>  spConnectedKF;

    // Search all keyframes that share a word with current frame
    {
        unique_lock<mutex> lock(database_mutex);

        spConnectedKF = query_key_frame.get_connected_key_frames();

        for (DBoW2::BowVector::const_iterator vit = query_key_frame.bow_vector.begin(), vend = query_key_frame.bow_vector.end(); vit != vend; vit++)
        {
            auto& lKFs = inverted_file[vit->first];

            for (auto lit = lKFs.begin(), lend = lKFs.end(); lit != lend; lit++)
            {
                auto pKFi = *lit;
                if (spConnectedKF.find(pKFi) != spConnectedKF.end())
                {
                    continue;
                }
                if (pKFi->place_recognition_query_id != query_key_frame.id)
                {
                    pKFi->place_recognition_words = 0;
                    pKFi->place_recognition_query_id = query_key_frame.id;
                    lKFsSharingWords.push_back(pKFi);
                }
                pKFi->place_recognition_words++;
            }
        }
    }
    if (lKFsSharingWords.empty())
    {
        return;
    }

    // Only compare against those keyframes that share enough words
    auto maxCommonWords = 0;
    for (auto lit = lKFsSharingWords.begin(), lend = lKFsSharingWords.end(); lit != lend; lit++)
    {
        if ((*lit)->place_recognition_words > maxCommonWords)
        {
            maxCommonWords = (*lit)->place_recognition_words;
        }
    }

    int minCommonWords = maxCommonWords * 0.8f;

    if (minCommonWords < min_words)
    {
        minCommonWords = min_words;
    }

    list<pair<float, key_frame *>> lScoreAndMatch;

    auto nscores = 0;

    // Compute similarity score.
    for (auto lit = lKFsSharingWords.begin(), lend = lKFsSharingWords.end(); lit != lend; lit++)
    {
        auto pKFi = *lit;

        if (pKFi->place_recognition_words > minCommonWords)
        {
            nscores++;
            float si                      = vocabulary.score(query_key_frame.bow_vector, pKFi->bow_vector);
            pKFi->place_recognition_score = si;
            lScoreAndMatch.push_back(make_pair(si, pKFi));
        }
    }

    if (lScoreAndMatch.empty())
    {
        return;
    }

    list<pair<float, key_frame *>> lAccScoreAndMatch;
    float                         bestAccScore = 0;

    // Lets now accumulate score by covisibility
    for (auto it = lScoreAndMatch.begin(), itend = lScoreAndMatch.end(); it != itend; it++)
    {
        auto pKFi     = it->second;
        auto vpNeighs = pKFi->get_best_covisibility_key_frames(10);

        auto bestScore = it->first;
        auto accScore  = bestScore;
        auto pBestKF   = pKFi;
        for (auto vit = vpNeighs.begin(), vend = vpNeighs.end(); vit != vend; vit++)
        {
            auto pKF2 = *vit;
            if (pKF2->place_recognition_query_id != query_key_frame.id)
            {
                continue;
            }

            accScore += pKF2->place_recognition_score;
            if (pKF2->place_recognition_score > bestScore)
            {
                pBestKF   = pKF2;
                bestScore = pKF2->place_recognition_score;
            }
        }
        lAccScoreAndMatch.push_back(make_pair(accScore, pBestKF));
        if (accScore > bestAccScore)
        {
            bestAccScore = accScore;
        }
    }

    // Return all those keyframes with a score higher than 0.75*bestScore
    auto minScoreToRetain = 0.75f * bestAccScore;
    set<key_frame *> spAlreadyAddedKF;
    loop_candidates.reserve(lAccScoreAndMatch.size());
    merge_candidates.reserve(lAccScoreAndMatch.size());
    for (auto it = lAccScoreAndMatch.begin(), itend = lAccScoreAndMatch.end(); it != itend; it++)
    {
        const auto& si = it->first;
        if (si > minScoreToRetain)
        {
            auto pKFi = it->second;
            if (!spAlreadyAddedKF.count(pKFi))
            {
                if (query_key_frame.get_map() == pKFi->get_map())
                {
                    loop_candidates.push_back(std::ref(*pKFi));
                }
                else
                {
                    merge_candidates.push_back(std::ref(*pKFi));
                }
                spAlreadyAddedKF.insert(pKFi);
            }
        }
    }
}

bool compFirst(const pair<float, key_frame *> &a, const pair<float, key_frame *> &b) { return a.first > b.first; }

void key_frame_database::detect_n_best_candidates(key_frame &query_key_frame, vector<reference_wrapper<key_frame>> &loop_candidates,
                                                   vector<reference_wrapper<key_frame>> &merge_candidates, int num_candidates)
{
    list<key_frame *> lKFsSharingWords;
    set<key_frame *>  spConnectedKF;

    // Search all keyframes that share a word with current frame
    {
        unique_lock<mutex> lock(database_mutex);

        spConnectedKF = query_key_frame.get_connected_key_frames();

        for (DBoW2::BowVector::const_iterator vit = query_key_frame.bow_vector.begin(), vend = query_key_frame.bow_vector.end(); vit != vend; vit++)
        {
            auto& lKFs = inverted_file[vit->first];

            for (auto lit = lKFs.begin(), lend = lKFs.end(); lit != lend; lit++)
            {
                auto pKFi = *lit;

                if (pKFi->place_recognition_query_id != query_key_frame.id)
                {
                    pKFi->place_recognition_words = 0;
                    if (!spConnectedKF.count(pKFi))
                    {

                        pKFi->place_recognition_query_id = query_key_frame.id;
                        lKFsSharingWords.push_back(pKFi);
                    }
                }
                pKFi->place_recognition_words++;
            }
        }
    }
    if (lKFsSharingWords.empty())
    {
        return;
    }

    // Only compare against those keyframes that share enough words
    auto maxCommonWords = 0;
    for (auto lit = lKFsSharingWords.begin(), lend = lKFsSharingWords.end(); lit != lend; lit++)
    {
        if ((*lit)->place_recognition_words > maxCommonWords)
        {
            maxCommonWords = (*lit)->place_recognition_words;
        }
    }

    int minCommonWords = maxCommonWords * 0.8f;

    list<pair<float, key_frame *>> lScoreAndMatch;

    auto nscores = 0;

    // Compute similarity score.
    for (auto lit = lKFsSharingWords.begin(), lend = lKFsSharingWords.end(); lit != lend; lit++)
    {
        auto pKFi = *lit;

        if (pKFi->place_recognition_words > minCommonWords)
        {
            nscores++;
            float si                      = vocabulary.score(query_key_frame.bow_vector, pKFi->bow_vector);
            pKFi->place_recognition_score = si;
            lScoreAndMatch.push_back(make_pair(si, pKFi));
        }
    }

    if (lScoreAndMatch.empty())
    {
        return;
    }

    list<pair<float, key_frame *>> lAccScoreAndMatch;
    float                         bestAccScore = 0;

    // Lets now accumulate score by covisibility
    for (auto it = lScoreAndMatch.begin(), itend = lScoreAndMatch.end(); it != itend; it++)
    {
        auto pKFi     = it->second;
        auto vpNeighs = pKFi->get_best_covisibility_key_frames(10);

        auto bestScore = it->first;
        auto accScore  = bestScore;
        auto pBestKF   = pKFi;
        for (auto vit = vpNeighs.begin(), vend = vpNeighs.end(); vit != vend; vit++)
        {
            auto pKF2 = *vit;
            if (pKF2->place_recognition_query_id != query_key_frame.id)
            {
                continue;
            }

            accScore += pKF2->place_recognition_score;
            if (pKF2->place_recognition_score > bestScore)
            {
                pBestKF   = pKF2;
                bestScore = pKF2->place_recognition_score;
            }
        }
        lAccScoreAndMatch.push_back(make_pair(accScore, pBestKF));
        if (accScore > bestAccScore)
        {
            bestAccScore = accScore;
        }
    }

    lAccScoreAndMatch.sort(compFirst);

    loop_candidates.reserve(num_candidates);
    merge_candidates.reserve(num_candidates);
    set<key_frame *>                         spAlreadyAddedKF;
    auto i  = 0;
    auto it = lAccScoreAndMatch.begin();
    while (std::cmp_less(i, lAccScoreAndMatch.size()) &&
           (std::cmp_less(loop_candidates.size(), num_candidates) || std::cmp_less(merge_candidates.size(), num_candidates)))
    {
        auto pKFi = it->second;
        if (pKFi->is_bad())
        {
            continue;
        }

        if (!spAlreadyAddedKF.count(pKFi))
        {
            if (query_key_frame.get_map() == pKFi->get_map() && std::cmp_less(loop_candidates.size(), num_candidates))
            {
                loop_candidates.push_back(std::ref(*pKFi));
            }
            else if (query_key_frame.get_map() != pKFi->get_map() && std::cmp_less(merge_candidates.size(), num_candidates) &&
                     !pKFi->get_map()->is_bad())
            {
                merge_candidates.push_back(std::ref(*pKFi));
            }
            spAlreadyAddedKF.insert(pKFi);
        }
        i++;
        it++;
    }
}

vector<reference_wrapper<key_frame>> key_frame_database::detect_relocalization_candidates(frame &query_frame, map &target_map)
{
    list<key_frame *> lKFsSharingWords;

    // Search all keyframes that share a word with current frame
    {
        unique_lock<mutex> lock(database_mutex);

        for (DBoW2::BowVector::const_iterator vit = query_frame.bow_vector.begin(), vend = query_frame.bow_vector.end(); vit != vend; vit++)
        {
            auto& lKFs = inverted_file[vit->first];

            for (auto lit = lKFs.begin(), lend = lKFs.end(); lit != lend; lit++)
            {
                auto pKFi = *lit;
                if (pKFi->relocalization_query_id != query_frame.id)
                {
                    pKFi->relocalization_words = 0;
                    pKFi->relocalization_query_id = query_frame.id;
                    lKFsSharingWords.push_back(pKFi);
                }
                pKFi->relocalization_words++;
            }
        }
    }
    if (lKFsSharingWords.empty())
    {
        return {};
    }

    // Only compare against those keyframes that share enough words
    auto maxCommonWords = 0;
    for (auto lit = lKFsSharingWords.begin(), lend = lKFsSharingWords.end(); lit != lend; lit++)
    {
        if ((*lit)->relocalization_words > maxCommonWords)
        {
            maxCommonWords = (*lit)->relocalization_words;
        }
    }

    int minCommonWords = maxCommonWords * 0.8f;

    list<pair<float, key_frame *>> lScoreAndMatch;

    auto nscores = 0;

    // Compute similarity score.
    for (auto lit = lKFsSharingWords.begin(), lend = lKFsSharingWords.end(); lit != lend; lit++)
    {
        auto pKFi = *lit;

        if (pKFi->relocalization_words > minCommonWords)
        {
            nscores++;
            float si                   = vocabulary.score(query_frame.bow_vector, pKFi->bow_vector);
            pKFi->relocalization_score = si;
            lScoreAndMatch.push_back(make_pair(si, pKFi));
        }
    }

    if (lScoreAndMatch.empty())
    {
        return {};
    }

    list<pair<float, key_frame *>> lAccScoreAndMatch;
    float                         bestAccScore = 0;

    // Lets now accumulate score by covisibility
    for (auto it = lScoreAndMatch.begin(), itend = lScoreAndMatch.end(); it != itend; it++)
    {
        auto pKFi     = it->second;
        auto vpNeighs = pKFi->get_best_covisibility_key_frames(10);

        auto bestScore = it->first;
        auto accScore  = bestScore;
        auto pBestKF   = pKFi;
        for (auto vit = vpNeighs.begin(), vend = vpNeighs.end(); vit != vend; vit++)
        {
            auto pKF2 = *vit;
            if (pKF2->relocalization_query_id != query_frame.id)
            {
                continue;
            }

            accScore += pKF2->relocalization_score;
            if (pKF2->relocalization_score > bestScore)
            {
                pBestKF   = pKF2;
                bestScore = pKF2->relocalization_score;
            }
        }
        lAccScoreAndMatch.push_back(make_pair(accScore, pBestKF));
        if (accScore > bestAccScore)
        {
            bestAccScore = accScore;
        }
    }

    // Return all those keyframes with a score higher than 0.75*bestScore
    auto minScoreToRetain = 0.75f * bestAccScore;
    set<key_frame *>    spAlreadyAddedKF;
    vector<reference_wrapper<key_frame>> relocalization_candidates;
    relocalization_candidates.reserve(lAccScoreAndMatch.size());
    for (auto it = lAccScoreAndMatch.begin(), itend = lAccScoreAndMatch.end(); it != itend; it++)
    {
        const auto& si = it->first;
        if (si > minScoreToRetain)
        {
            auto pKFi = it->second;
            if (pKFi->get_map() != &target_map)
            {
                continue;
            }
            if (!spAlreadyAddedKF.count(pKFi))
            {
                relocalization_candidates.push_back(std::ref(*pKFi));
                spAlreadyAddedKF.insert(pKFi);
            }
        }
    }

    return relocalization_candidates;
}

} // namespace zenslam
