#pragma once

#include "bow_type.h"

#include <fstream>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>

#include <DBoW2/BowVector.h>
#include <DBoW2/FeatureVector.h>

// Legacy core headers rely on unqualified standard-library names.
using namespace std;

namespace zenslam
{
class dbow2_vocabulary;
class dbow3_vocabulary;
class fbow_vocabulary;

/** Runtime-selectable place recognition with stable DBoW2 vector/atlas types. */
class place_vocabulary
{
  public:
    explicit place_vocabulary(const std::string &filename, bow_type type = bow_type::dbow2);
    ~place_vocabulary();

    unsigned int size() const;
    int          descriptor_type() const;
    int          descriptor_size() const;
    /** Group features at least two levels below the root (or at leaves for shallower trees), without changing BoW weights. */
    void     transform(const std::vector<cv::Mat> &features, DBoW2::BowVector &bow, DBoW2::FeatureVector &nodes, int levels_up) const;
    double   score(const DBoW2::BowVector &left, const DBoW2::BowVector &right) const;
    bow_type backend() const;
    void     set_backend(bow_type type);

  private:
    std::string                       _filename;
    std::optional<bow_type>           _bow_type;
    mutable std::shared_mutex         _mutex;
    std::unique_ptr<dbow2_vocabulary> _dbow2;
    std::unique_ptr<dbow3_vocabulary> _dbow3;
    std::unique_ptr<fbow_vocabulary>  _fbow;
};
} // namespace zenslam
