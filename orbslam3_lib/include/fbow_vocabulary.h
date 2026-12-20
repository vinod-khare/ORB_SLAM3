#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>

#include <DBoW2/BowVector.h>
#include <DBoW2/FeatureVector.h>

namespace zenslam
{
class binary_fbow_vocabulary;

/** Isolates FBOW headers from the DBoW backends. */
class fbow_vocabulary
{
  public:
    explicit fbow_vocabulary(const std::string &filename);
    ~fbow_vocabulary();

    unsigned int size() const;
    int          descriptor_type() const;
    int          descriptor_size() const;
    void         transform(const std::vector<cv::Mat> &features, DBoW2::BowVector &bow, DBoW2::FeatureVector &nodes, int levels_up) const;
    double       score(const DBoW2::BowVector &left, const DBoW2::BowVector &right) const;
    int          depth() const;

  private:
    std::unique_ptr<binary_fbow_vocabulary> _vocabulary;
};
} // namespace zenslam
