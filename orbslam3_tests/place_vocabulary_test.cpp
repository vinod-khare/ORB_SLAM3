#include "frame.h"
#include "key_frame_database.h"
#include "place_vocabulary.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <latch>
#include <thread>

#include <opencv2/core.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

void write_vocabulary_fixture(const std::string &filename, int scoring, int weighting, int descriptor_type = CV_8U, int descriptor_size = 32, int levels = 6);

namespace
{
#if ORB_SLAM3_HAS_DBOW3
#define DBOW_BACKENDS zenslam::bow_type::dbow2, zenslam::bow_type::dbow3
#else
#define DBOW_BACKENDS zenslam::bow_type::dbow2
#endif

zenslam::bow_type other_dbow_backend(zenslam::bow_type backend) { return backend == zenslam::bow_type::dbow2 ? zenslam::bow_type::dbow3 : zenslam::bow_type::dbow2; }

struct vocabulary_file
{
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("orbslam3_vocabulary_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".dbow3");
    std::vector<cv::Mat>  features;

    vocabulary_file(int scoring = 0, int weighting = 0, int descriptor_type = CV_8U, int descriptor_size = 32)
    {
        write_vocabulary_fixture(path.string(), scoring, weighting, descriptor_type, descriptor_size);
        for (auto id = 1; id < 127; ++id)
        {
            const auto leaf = id >= 63;
            cv::Mat    descriptor(1, descriptor_size, descriptor_type);
            for (auto column = 0; column < descriptor_size; ++column)
            {
                const auto value = (id * 37 + column * 13) % 256;
                if (descriptor_type == CV_8U)
                {
                    descriptor.at<unsigned char>(0, column) = static_cast<unsigned char>(value);
                }
                else
                {
                    descriptor.at<float>(0, column) = static_cast<float>(value) / 255.0f;
                }
            }
            if (leaf)
            {
                features.push_back(descriptor);
            }
        }
    }
    ~vocabulary_file() { std::filesystem::remove(path); }
};
} // namespace

TEST_CASE("Text vocabularies are rejected by the binary loader", "[dbow-binary]")
{
    const vocabulary_file file;
    std::ofstream(file.path) << "2 6 0 0\n";
    const auto backend = GENERATE(DBOW_BACKENDS);
    REQUIRE_THROWS(zenslam::place_vocabulary(file.path.string(), backend));
}

TEST_CASE("Missing and empty binary vocabularies are rejected", "[dbow-binary]")
{
    const vocabulary_file file;
    const auto            backend = GENERATE(DBOW_BACKENDS);
    std::filesystem::resize_file(file.path, 0);
    REQUIRE_THROWS(zenslam::place_vocabulary(file.path.string(), backend));
    std::filesystem::remove(file.path);
    REQUIRE_THROWS(zenslam::place_vocabulary(file.path.string(), backend));
}

TEST_CASE("DBoW2 rejects truncated binary vocabulary payloads", "[dbow-binary]")
{
    const vocabulary_file file;
    const auto            size     = std::filesystem::file_size(file.path);
    const auto            retained = GENERATE(13u, 32u, 100u);
    std::filesystem::resize_file(file.path, std::min<std::uintmax_t>(retained, size - 1));
    REQUIRE_THROWS(zenslam::place_vocabulary(file.path.string(), zenslam::bow_type::dbow2));
}

TEST_CASE("Place recognition accepts the supported binary and floating-point descriptor formats", "[dbow]")
{
    const auto                backend = GENERATE(DBOW_BACKENDS);
    const auto                format  = GENERATE(std::pair{CV_8U, 32}, std::pair{CV_8U, 64}, std::pair{CV_32F, 64}, std::pair{CV_32F, 128}, std::pair{CV_32F, 200}, std::pair{CV_32F, 120});
    const vocabulary_file     file(0, 0, format.first, format.second);
    zenslam::place_vocabulary vocabulary(file.path.string(), backend);
    REQUIRE(vocabulary.descriptor_type() == format.first);
    REQUIRE(vocabulary.descriptor_size() == format.second);
    DBoW2::BowVector     bow;
    DBoW2::FeatureVector nodes;
    vocabulary.transform(file.features, bow, nodes, 4);
    REQUIRE_FALSE(bow.empty());
    REQUIRE_FALSE(nodes.empty());
#if ORB_SLAM3_HAS_DBOW3
    const auto score = vocabulary.score(bow, bow);
    vocabulary.set_backend(other_dbow_backend(backend));
    DBoW2::BowVector     switched_bow;
    DBoW2::FeatureVector switched_nodes;
    vocabulary.transform(file.features, switched_bow, switched_nodes, 4);
    REQUIRE(switched_bow == bow);
    REQUIRE(switched_nodes == nodes);
    REQUIRE(vocabulary.score(bow, switched_bow) == Catch::Approx(score));
#endif
}

TEST_CASE("Place recognition rejects features that do not match the vocabulary format", "[dbow]")
{
    const vocabulary_file     file(0, 0, CV_32F, 128);
    const auto                backend = GENERATE(DBOW_BACKENDS);
    zenslam::place_vocabulary vocabulary(file.path.string(), backend);
    DBoW2::BowVector          bow;
    DBoW2::FeatureVector      nodes;
    bow[1] = 0.5;
    nodes[1].push_back(0);
    const std::vector<cv::Mat> incompatible{cv::Mat::zeros(1, 32, CV_8U)};
    REQUIRE_THROWS_WITH(vocabulary.transform(incompatible, bow, nodes, 4), Catch::Matchers::ContainsSubstring("does not match"));
    REQUIRE(bow.empty());
    REQUIRE(nodes.empty());
}

TEST_CASE("Shallow vocabularies retain discriminative feature nodes for matching", "[dbow]")
{
    const auto            backend = GENERATE(DBOW_BACKENDS);
    const auto            levels  = GENERATE(1, 2, 4, 6);
    const auto            format  = GENERATE(std::pair{CV_8U, 32}, std::pair{CV_32F, 128});
    const vocabulary_file file(0, 0, format.first, format.second);
    write_vocabulary_fixture(file.path.string(), 0, 0, format.first, format.second, levels);
    zenslam::place_vocabulary vocabulary(file.path.string(), backend);
    DBoW2::BowVector          bow;
    DBoW2::FeatureVector      nodes;
    vocabulary.transform(file.features, bow, nodes, 4);
    REQUIRE_FALSE(nodes.empty());
    const auto matching_level = std::min(2, levels);
    for (const auto &[node, indices] : nodes)
    {
        REQUIRE(node >= (1u << matching_level) - 1);
        REQUIRE(node < (1u << (matching_level + 1)) - 1);
        REQUIRE_FALSE(indices.empty());
    }

    DBoW2::BowVector     leaf_bow;
    DBoW2::FeatureVector leaf_nodes;
    vocabulary.transform(file.features, leaf_bow, leaf_nodes, 0);
    REQUIRE(bow == leaf_bow);
#if ORB_SLAM3_HAS_DBOW3
    vocabulary.set_backend(other_dbow_backend(backend));
    DBoW2::BowVector     switched_bow;
    DBoW2::FeatureVector switched_nodes;
    vocabulary.transform(file.features, switched_bow, switched_nodes, 4);
    REQUIRE(switched_bow == bow);
    REQUIRE(switched_nodes == nodes);
#endif
}

TEST_CASE("DBoW backends preserve word IDs, feature nodes, scores and runtime switching", "[dbow]")
{
    const vocabulary_file     file;
    zenslam::place_vocabulary vocabulary(file.path.string());
    REQUIRE(vocabulary.backend() == zenslam::bow_type::dbow2);
    REQUIRE(vocabulary.size() == 64);
    DBoW2::BowVector     bow;
    DBoW2::FeatureVector nodes;
    vocabulary.transform(file.features, bow, nodes, 4);
    REQUIRE_FALSE(bow.empty());
    REQUIRE_FALSE(nodes.empty());
    const auto score = vocabulary.score(bow, bow);
    REQUIRE(score == Catch::Approx(1));
#if ORB_SLAM3_HAS_DBOW3
    vocabulary.set_backend(zenslam::bow_type::dbow3);
    REQUIRE(vocabulary.backend() == zenslam::bow_type::dbow3);
    REQUIRE(vocabulary.size() == 64);
#else
    REQUIRE_THROWS_WITH(vocabulary.set_backend(zenslam::bow_type::dbow3), "Code not compiled with DBoW3");
#endif
    DBoW2::BowVector     bow3;
    DBoW2::FeatureVector nodes3;
    vocabulary.transform(file.features, bow3, nodes3, 4);
    REQUIRE(bow3 == bow);
    REQUIRE(nodes3 == nodes);
    REQUIRE(vocabulary.score(bow, bow3) == Catch::Approx(score));
    vocabulary.transform({}, bow3, nodes3, 4);
    REQUIRE(bow3.empty());
    REQUIRE(nodes3.empty());
    vocabulary.set_backend(zenslam::bow_type::dbow2);
    vocabulary.transform(file.features, bow3, nodes3, 4);
    REQUIRE(bow3 == bow);
    REQUIRE(nodes3 == nodes);
    REQUIRE_THROWS_WITH(vocabulary.set_backend(static_cast<zenslam::bow_type>(3)), "Invalid bow_type");
    REQUIRE(vocabulary.backend() == zenslam::bow_type::dbow2);
}

TEST_CASE("Failed backend switches retain a usable vocabulary", "[dbow]")
{
    vocabulary_file           file;
    const auto                initial = GENERATE(DBOW_BACKENDS);
    zenslam::place_vocabulary vocabulary(file.path.string(), initial);
    std::filesystem::remove(file.path);
    REQUIRE_THROWS(vocabulary.set_backend(other_dbow_backend(initial)));
    REQUIRE(vocabulary.backend() == initial);
    REQUIRE(vocabulary.size() == 64);
    DBoW2::BowVector     bow;
    DBoW2::FeatureVector nodes;
    REQUIRE_NOTHROW(vocabulary.transform(file.features, bow, nodes, 4));
    REQUIRE_FALSE(bow.empty());
}

#if ORB_SLAM3_HAS_DBOW3
TEST_CASE("DBoW backends agree for every binary-vocabulary scoring and weighting mode", "[dbow]")
{
    const int scoring   = GENERATE(0, 1, 2, 3, 4, 5);
    const int weighting = GENERATE(0, 1, 2, 3);
    CAPTURE(scoring, weighting);
    const vocabulary_file      file(scoring, weighting);
    zenslam::place_vocabulary  vocabulary(file.path.string());
    const std::vector<cv::Mat> subset(file.features.begin(), file.features.begin() + 16);
    DBoW2::BowVector           reference;
    DBoW2::BowVector           candidate;
    DBoW2::FeatureVector       reference_nodes;
    DBoW2::FeatureVector       candidate_nodes;
    vocabulary.transform(file.features, reference, reference_nodes, 4);
    vocabulary.transform(subset, candidate, candidate_nodes, 4);
    const auto expected_score = vocabulary.score(reference, candidate);
    vocabulary.set_backend(zenslam::bow_type::dbow3);
    DBoW2::BowVector     actual;
    DBoW2::FeatureVector actual_nodes;
    vocabulary.transform(subset, actual, actual_nodes, 4);
    REQUIRE(actual == candidate);
    REQUIRE(actual_nodes == candidate_nodes);
    REQUIRE(vocabulary.score(reference, actual) == Catch::Approx(expected_score).margin(1e-9));
}

TEST_CASE("Vocabulary queries remain valid while the backend changes", "[dbow]")
{
    const vocabulary_file     file;
    zenslam::place_vocabulary vocabulary(file.path.string());
    DBoW2::BowVector          expected;
    DBoW2::FeatureVector      expected_nodes;
    vocabulary.transform(file.features, expected, expected_nodes, 4);
    std::atomic<bool> valid{true};
    std::atomic<int>  queries{0};
    std::latch        started{1};
    std::jthread      worker(
        [&](std::stop_token stop)
        {
            do
            {
                DBoW2::BowVector     bow;
                DBoW2::FeatureVector nodes;
                vocabulary.transform(file.features, bow, nodes, 4);
                if (bow != expected || nodes != expected_nodes || vocabulary.score(bow, expected) < 0.999999)
                {
                    valid = false;
                }
                if (++queries == 1)
                {
                    started.count_down();
                }
            } while (!stop.stop_requested());
        });
    started.wait();
    for (int i = 0; i < 8; ++i)
    {
        vocabulary.set_backend(i % 2 == 0 ? zenslam::bow_type::dbow3 : zenslam::bow_type::dbow2);
    }
    worker.request_stop();
    worker.join();
    REQUIRE(valid.load());
    REQUIRE(queries.load() > 0);
}
#else
TEST_CASE("Unavailable DBoW3 is rejected before loading a vocabulary", "[dbow]")
{
    REQUIRE_THROWS_WITH(zenslam::place_vocabulary("missing.dbow3", zenslam::bow_type::dbow3), "Code not compiled with DBoW3");
}
#endif

TEST_CASE("Generated TUM-VI FBOW vocabularies load and transform descriptors", "[dbow][fbow]")
{
    const struct
    {
        const char *filename;
        int         descriptor_type;
        int         descriptor_size;
    } vocabularies[] = {
        { "vocab/TUMVI_ORB.fbow",  CV_8U,  32},
        {"vocab/TUMVI_SIFT.fbow", CV_32F, 128},
    };

    for (const auto &entry : vocabularies)
    {
        CAPTURE(entry.filename);
        if (!std::filesystem::exists(entry.filename))
        {
            continue;
        }
#if ORB_SLAM3_HAS_FBOW
        zenslam::place_vocabulary vocabulary(entry.filename, zenslam::bow_type::fbow);
        REQUIRE(vocabulary.descriptor_type() == entry.descriptor_type);
        REQUIRE(vocabulary.descriptor_size() == entry.descriptor_size);
        cv::Mat descriptors(16, entry.descriptor_size, entry.descriptor_type);
        cv::RNG random(42);
        random.fill(descriptors, cv::RNG::UNIFORM, 0, 256);
        std::vector<cv::Mat> features;
        for (auto row = 0; row < descriptors.rows; ++row)
        {
            features.push_back(descriptors.row(row));
        }
        DBoW2::BowVector     bow;
        DBoW2::FeatureVector nodes;
        vocabulary.transform(features, bow, nodes, 4);
        REQUIRE_FALSE(bow.empty());
        REQUIRE_FALSE(nodes.empty());
        REQUIRE(vocabulary.score(bow, bow) == Catch::Approx(1));
#endif
    }
}

TEST_CASE("Keyframe database accepts sparse vocabulary word IDs", "[key_frame_database]")
{
    const vocabulary_file       file;
    zenslam::place_vocabulary   vocabulary(file.path.string());
    zenslam::key_frame_database database(vocabulary);
    zenslam::frame              frame;
    zenslam::map                map;
    zenslam::key_frame          keyframe(frame, &map, nullptr);
    constexpr unsigned int      sparse_word_id = 169947;
    keyframe.bow_vector[sparse_word_id]        = 1.0;

    REQUIRE_NOTHROW(database.add(&keyframe));
    REQUIRE_NOTHROW(database.erase(&keyframe));
}

TEST_CASE("Full ORB binary vocabulary preserves DBoW word and node identities", "[.][dbow-full]")
{
    const auto *filename = std::getenv("ORBSLAM3_TEST_VOCABULARY");
    if (!filename)
    {
        SKIP("Set ORBSLAM3_TEST_VOCABULARY to an ORBvoc.dbow3 path");
    }
    zenslam::place_vocabulary vocabulary(filename);
    const auto                words = vocabulary.size();
    cv::Mat                   descriptors(256, 32, CV_8U);
    cv::RNG                   random(42);
    random.fill(descriptors, cv::RNG::UNIFORM, 0, 256);
    std::vector<cv::Mat> features;
    for (auto row = 0; row < descriptors.rows; ++row)
    {
        features.push_back(descriptors.row(row));
    }
    DBoW2::BowVector     expected;
    DBoW2::FeatureVector expected_nodes;
    vocabulary.transform(features, expected, expected_nodes, 4);
    const std::vector<cv::Mat> subset(features.begin(), features.begin() + 32);
    DBoW2::BowVector           candidate;
    DBoW2::FeatureVector       candidate_nodes;
    vocabulary.transform(subset, candidate, candidate_nodes, 4);
    const auto score = vocabulary.score(expected, candidate);
    REQUIRE(words > 0);
    REQUIRE_FALSE(expected.empty());
    REQUIRE_FALSE(expected_nodes.empty());
    REQUIRE(vocabulary.score(expected, expected) == Catch::Approx(1));
    REQUIRE(score >= 0);
#if ORB_SLAM3_HAS_DBOW3
    vocabulary.set_backend(zenslam::bow_type::dbow3);
    REQUIRE(vocabulary.size() == words);
    DBoW2::BowVector     actual;
    DBoW2::FeatureVector actual_nodes;
    vocabulary.transform(features, actual, actual_nodes, 4);
    REQUIRE(actual_nodes == expected_nodes);
    REQUIRE(actual.size() == expected.size());
    for (const auto &[word, weight] : expected)
    {
        REQUIRE(actual.contains(word));
        REQUIRE(actual.at(word) == Catch::Approx(weight).epsilon(1e-6));
    }
    REQUIRE(vocabulary.score(actual, candidate) == Catch::Approx(score).epsilon(1e-6));
#endif
}
