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

#include "pinhole.h"

namespace zenslam
{

long unsigned int geometric_camera::next_id = 0;

cv::Point2f pinhole::project(const cv::Point3f &p3D) { return cv::Point2f(parameters[0] * p3D.x / p3D.z + parameters[2], parameters[1] * p3D.y / p3D.z + parameters[3]); }

Eigen::Vector2d pinhole::project(const Eigen::Vector3d &v3D)
{
    Eigen::Vector2d res;
    res[0] = parameters[0] * v3D[0] / v3D[2] + parameters[2];
    res[1] = parameters[1] * v3D[1] / v3D[2] + parameters[3];

    return res;
}

Eigen::Vector2f pinhole::project(const Eigen::Vector3f &v3D)
{
    Eigen::Vector2f res;
    res[0] = parameters[0] * v3D[0] / v3D[2] + parameters[2];
    res[1] = parameters[1] * v3D[1] / v3D[2] + parameters[3];

    return res;
}

Eigen::Vector2f pinhole::project_mat(const cv::Point3f &p3D)
{
    const auto point = this->project(p3D);
    return Eigen::Vector2f(point.x, point.y);
}

float pinhole::uncertainty2(const Eigen::Matrix<double, 2, 1> &p2D) { return 1.0; }

Eigen::Vector3f pinhole::unproject_eigen(const cv::Point2f &p2D) { return Eigen::Vector3f((p2D.x - parameters[2]) / parameters[0], (p2D.y - parameters[3]) / parameters[1], 1.f); }

cv::Point3f pinhole::unproject(const cv::Point2f &p2D) { return cv::Point3f((p2D.x - parameters[2]) / parameters[0], (p2D.y - parameters[3]) / parameters[1], 1.f); }

Eigen::Matrix<double, 2, 3> pinhole::project_jacobian(const Eigen::Vector3d &v3D)
{
    Eigen::Matrix<double, 2, 3> Jac;
    Jac(0, 0) = parameters[0] / v3D[2];
    Jac(0, 1) = 0.f;
    Jac(0, 2) = -parameters[0] * v3D[0] / (v3D[2] * v3D[2]);
    Jac(1, 0) = 0.f;
    Jac(1, 1) = parameters[1] / v3D[2];
    Jac(1, 2) = -parameters[1] * v3D[1] / (v3D[2] * v3D[2]);

    return Jac;
}

bool pinhole::reconstruct_with_two_views(const std::vector<cv::KeyPoint> &vKeys1,
                                         const std::vector<cv::KeyPoint> &vKeys2,
                                         const std::vector<int>          &vMatches12,
                                         Sophus::SE3f                    &T21,
                                         std::vector<cv::Point3f>        &vP3D,
                                         std::vector<bool>               &vbTriangulated)
{
    if (!_two_view_reconstruction)
    {
        const auto K        = this->to_k_eigen();
        _two_view_reconstruction = new two_view_reconstruction(K);
    }

    return _two_view_reconstruction->reconstruct(vKeys1, vKeys2, vMatches12, T21, vP3D, vbTriangulated);
}

cv::Mat pinhole::to_k()
{
    auto K = cv::Mat(cv::Matx33f(parameters[0], 0.f, parameters[2], 0.f, parameters[1], parameters[3], 0.f, 0.f, 1.f));
    return K;
}

Eigen::Matrix3f pinhole::to_k_eigen()
{
    Eigen::Matrix3f K;
    K << parameters[0], 0.f, parameters[2], 0.f, parameters[1], parameters[3], 0.f, 0.f, 1.f;
    return K;
}

bool pinhole::epipolar_constrain(
    geometric_camera &pCamera2, const cv::KeyPoint &kp1, const cv::KeyPoint &kp2, const Eigen::Matrix3f &R12, const Eigen::Vector3f &t12, const float sigmaLevel, const float unc)
{
    // Compute Fundamental Matrix
    const auto t12x = Sophus::SO3f::hat(t12);
    auto K1   = this->to_k_eigen();
    const auto K2   = pCamera2.to_k_eigen();
    Eigen::Matrix3f F12  = K1.transpose().inverse() * t12x * R12 * K2.inverse();

    // Epipolar line in second image l = x1'F12 = [a b c]
    const auto a = kp1.pt.x * F12(0, 0) + kp1.pt.y * F12(1, 0) + F12(2, 0);
    const auto b = kp1.pt.x * F12(0, 1) + kp1.pt.y * F12(1, 1) + F12(2, 1);
    const auto c = kp1.pt.x * F12(0, 2) + kp1.pt.y * F12(1, 2) + F12(2, 2);

    const auto num = a * kp2.pt.x + b * kp2.pt.y + c;

    const auto den = a * a + b * b;

    if (den == 0)
    {
        return false;
    }

    const auto dsqr = num * num / den;

    return dsqr < 3.84 * unc;
}

std::ostream &operator<<(std::ostream &os, const pinhole &ph)
{
    os << ph.parameters[0] << " " << ph.parameters[1] << " " << ph.parameters[2] << " " << ph.parameters[3];
    return os;
}

std::istream &operator>>(std::istream &is, pinhole &ph)
{
    float nextParam;
    for (size_t i = 0; i < 4; i++)
    {
        assert(is.good()); // Make sure the input stream is good
        is >> nextParam;
        ph.parameters[i] = nextParam;
    }
    return is;
}

bool pinhole::is_equal(const geometric_camera &pCam) const
{
    if (pCam.get_type() != geometric_camera::cam_pinhole)
    {
        return false;
    }

    if (size() != pCam.size())
    {
        return false;
    }

    auto is_same_camera = true;
    for (size_t i = 0; i < size(); ++i)
    {
        if (abs(parameters[i] - pCam.get_parameter(i)) > 1e-6)
        {
            is_same_camera = false;
            break;
        }
    }
    return is_same_camera;
}
} // namespace zenslam
