#include "fbow_vocabulary.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#if ORB_SLAM3_HAS_FBOW
#include <fbow/vocabulary.h>
#endif

namespace zenslam
{
#if ORB_SLAM3_HAS_FBOW
class binary_fbow_vocabulary : public fbow::Vocabulary
{
};

fbow_vocabulary::fbow_vocabulary(const std::string &filename) : _vocabulary(std::make_unique<binary_fbow_vocabulary>())
{
    std::ifstream stream(filename, std::ios::binary);
    if (!stream || stream.peek() == std::char_traits<char>::eof())
    {
        throw std::runtime_error("Cannot open binary vocabulary: " + filename);
    }
    _vocabulary->fromStream(stream);
    const auto descriptor_type = static_cast<int>(_vocabulary->getDescType());
    if (!stream || !_vocabulary->isValid() || (descriptor_type != CV_8U && descriptor_type != CV_32F) || _vocabulary->getDescSize() <= 0)
    {
        throw std::runtime_error("Place recognition requires a valid FBOW vocabulary with CV_8U or CV_32F descriptors: " + filename);
    }
}

fbow_vocabulary::~fbow_vocabulary() = default;

unsigned int fbow_vocabulary::size() const { return static_cast<unsigned int>(_vocabulary->size()); }

int fbow_vocabulary::descriptor_type() const { return static_cast<int>(_vocabulary->getDescType()); }

int fbow_vocabulary::descriptor_size() const { return static_cast<int>(_vocabulary->getDescSize()); }

int fbow_vocabulary::depth() const
{
    const auto branching = _vocabulary->getK();
    if (branching < 2)
    {
        return 0;
    }
    std::uint64_t nodes  = 1;
    int           result = 0;
    while (nodes < _vocabulary->size() + 1)
    {
        nodes = nodes * branching + 1;
        ++result;
    }
    return result;
}

void fbow_vocabulary::transform(const std::vector<cv::Mat> &features, DBoW2::BowVector &bow, DBoW2::FeatureVector &nodes, int levels_up) const
{
    bow.clear();
    nodes.clear();
    if (features.empty())
    {
        return;
    }

    cv::Mat descriptors(static_cast<int>(features.size()), descriptor_size(), descriptor_type());
    for (std::size_t index = 0; index < features.size(); ++index)
    {
        features[index].copyTo(descriptors.row(static_cast<int>(index)));
    }

    fbow::BoWVector     fbow_bow;
    fbow::BoWFeatVector fbow_nodes;
    const auto          store_level = std::clamp(depth() - levels_up, 0, depth());
    _vocabulary->transform(descriptors, static_cast<int>(store_level), fbow_bow, fbow_nodes);
    for (const auto &[word, weight] : fbow_bow)
    {
        bow[word] = static_cast<double>(weight);
    }
    for (const auto &[node, indices] : fbow_nodes)
    {
        nodes[node].assign(indices.begin(), indices.end());
    }
}

double fbow_vocabulary::score(const DBoW2::BowVector &left, const DBoW2::BowVector &right) const
{
    fbow::BoWVector fbow_left;
    fbow::BoWVector fbow_right;
    for (const auto &[word, weight] : left)
    {
        float value     = static_cast<float>(weight);
        fbow_left[word] = value;
    }
    for (const auto &[word, weight] : right)
    {
        float value      = static_cast<float>(weight);
        fbow_right[word] = value;
    }
    return fbow::BoWVector::score(fbow_left, fbow_right);
}
#else
class binary_fbow_vocabulary
{
};

fbow_vocabulary::fbow_vocabulary(const std::string &) { throw std::runtime_error("Code not compiled with FBOW"); }
fbow_vocabulary::~fbow_vocabulary() = default;
unsigned int fbow_vocabulary::size() const { throw std::runtime_error("Code not compiled with FBOW"); }
int          fbow_vocabulary::descriptor_type() const { throw std::runtime_error("Code not compiled with FBOW"); }
int          fbow_vocabulary::descriptor_size() const { throw std::runtime_error("Code not compiled with FBOW"); }
int          fbow_vocabulary::depth() const { throw std::runtime_error("Code not compiled with FBOW"); }
void         fbow_vocabulary::transform(const std::vector<cv::Mat> &, DBoW2::BowVector &, DBoW2::FeatureVector &, int) const { throw std::runtime_error("Code not compiled with FBOW"); }
double       fbow_vocabulary::score(const DBoW2::BowVector &, const DBoW2::BowVector &) const { throw std::runtime_error("Code not compiled with FBOW"); }
#endif
} // namespace zenslam
