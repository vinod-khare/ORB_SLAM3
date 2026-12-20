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

#include "kannala_brandt8.h"

#include <opencv2/calib3d.hpp>

namespace zenslam
{

cv::Point2f kannala_brandt8::project(const cv::Point3f &p3D)
{
    const auto x2_plus_y2 = p3D.x * p3D.x + p3D.y * p3D.y;
    const auto theta      = atan2f(sqrtf(x2_plus_y2), p3D.z);
    const auto psi        = atan2f(p3D.y, p3D.x);

    const auto theta2 = theta * theta;
    const auto theta3 = theta * theta2;
    const auto theta5 = theta3 * theta2;
    const auto theta7 = theta5 * theta2;
    const auto theta9 = theta7 * theta2;
    const auto r      = theta + parameters[4] * theta3 + parameters[5] * theta5 + parameters[6] * theta7 + parameters[7] * theta9;

    return cv::Point2f(parameters[0] * r * cos(psi) + parameters[2], parameters[1] * r * sin(psi) + parameters[3]);
}

Eigen::Vector2d kannala_brandt8::project(const Eigen::Vector3d &v3D)
{
    const auto x2_plus_y2 = v3D[0] * v3D[0] + v3D[1] * v3D[1];
    const double theta      = atan2f(sqrtf(x2_plus_y2), v3D[2]);
    const double psi        = atan2f(v3D[1], v3D[0]);

    const auto theta2 = theta * theta;
    const auto theta3 = theta * theta2;
    const auto theta5 = theta3 * theta2;
    const auto theta7 = theta5 * theta2;
    const auto theta9 = theta7 * theta2;
    const auto r      = theta + parameters[4] * theta3 + parameters[5] * theta5 + parameters[6] * theta7 + parameters[7] * theta9;

    Eigen::Vector2d res;
    res[0] = parameters[0] * r * cos(psi) + parameters[2];
    res[1] = parameters[1] * r * sin(psi) + parameters[3];

    return res;
}

Eigen::Vector2f kannala_brandt8::project(const Eigen::Vector3f &v3D)
{
    const auto x2_plus_y2 = v3D[0] * v3D[0] + v3D[1] * v3D[1];
    const auto theta      = atan2f(sqrtf(x2_plus_y2), v3D[2]);
    const auto psi        = atan2f(v3D[1], v3D[0]);

    const auto theta2 = theta * theta;
    const auto theta3 = theta * theta2;
    const auto theta5 = theta3 * theta2;
    const auto theta7 = theta5 * theta2;
    const auto theta9 = theta7 * theta2;
    const auto r      = theta + parameters[4] * theta3 + parameters[5] * theta5 + parameters[6] * theta7 + parameters[7] * theta9;

    Eigen::Vector2f res;
    res[0] = parameters[0] * r * cos(psi) + parameters[2];
    res[1] = parameters[1] * r * sin(psi) + parameters[3];

    return res;
}

Eigen::Vector2f kannala_brandt8::project_mat(const cv::Point3f &p3D)
{
    const auto point = this->project(p3D);
    return Eigen::Vector2f(point.x, point.y);
}

float kannala_brandt8::uncertainty2(const Eigen::Matrix<double, 2, 1> &p2D) { return 1.f; }

Eigen::Vector3f kannala_brandt8::unproject_eigen(const cv::Point2f &p2D)
{
    const auto ray = this->unproject(p2D);
    return Eigen::Vector3f(ray.x, ray.y, ray.z);
}

cv::Point3f kannala_brandt8::unproject(const cv::Point2f &p2D)
{
    // Use Newthon method to solve for theta with good precision (err ~ e-6)
    const cv::Point2f pw((p2D.x - parameters[2]) / parameters[0], (p2D.y - parameters[3]) / parameters[1]);
    auto scale   = 1.f;
    auto theta_d = sqrtf(pw.x * pw.x + pw.y * pw.y);
    theta_d             = fminf(fmaxf(-CV_PI / 2.f, theta_d), CV_PI / 2.f);

    if (theta_d > 1e-8)
    {
        // Compensate distortion iteratively
        auto theta = theta_d;

        for (auto j = 0; j < 10; j++)
        {
            auto theta2 = theta * theta, theta4 = theta2 * theta2, theta6 = theta4 * theta2, theta8 = theta4 * theta4;
            auto k0_theta2 = parameters[4] * theta2, k1_theta4 = parameters[5] * theta4;
            auto k2_theta6 = parameters[6] * theta6, k3_theta8 = parameters[7] * theta8;
            const auto theta_fix = (theta * (1 + k0_theta2 + k1_theta4 + k2_theta6 + k3_theta8) - theta_d) / (1 + 3 * k0_theta2 + 5 * k1_theta4 + 7 * k2_theta6 + 9 * k3_theta8);
            theta           = theta - theta_fix;
            if (fabsf(theta_fix) < _precision)
            {
                break;
            }
        }
        scale = std::tan(theta) / theta_d;
    }

    return cv::Point3f(pw.x * scale, pw.y * scale, 1.f);
}

Eigen::Matrix<double, 2, 3> kannala_brandt8::project_jacobian(const Eigen::Vector3d &v3D)
{
    auto x2 = v3D[0] * v3D[0], y2 = v3D[1] * v3D[1], z2 = v3D[2] * v3D[2];
    const auto r2    = x2 + y2;
    const auto r     = sqrt(r2);
    const auto r3    = r2 * r;
    const auto theta = atan2(r, v3D[2]);

    auto theta2 = theta * theta, theta3 = theta2 * theta;
    auto theta4 = theta2 * theta2, theta5 = theta4 * theta;
    auto theta6 = theta2 * theta4, theta7 = theta6 * theta;
    auto theta8 = theta4 * theta4, theta9 = theta8 * theta;

    const auto f  = theta + theta3 * parameters[4] + theta5 * parameters[5] + theta7 * parameters[6] + theta9 * parameters[7];
    const auto fd = 1 + 3 * parameters[4] * theta2 + 5 * parameters[5] * theta4 + 7 * parameters[6] * theta6 + 9 * parameters[7] * theta8;

    Eigen::Matrix<double, 2, 3> JacGood;
    JacGood(0, 0) = parameters[0] * (fd * v3D[2] * x2 / (r2 * (r2 + z2)) + f * y2 / r3);
    JacGood(1, 0) = parameters[1] * (fd * v3D[2] * v3D[1] * v3D[0] / (r2 * (r2 + z2)) - f * v3D[1] * v3D[0] / r3);

    JacGood(0, 1) = parameters[0] * (fd * v3D[2] * v3D[1] * v3D[0] / (r2 * (r2 + z2)) - f * v3D[1] * v3D[0] / r3);
    JacGood(1, 1) = parameters[1] * (fd * v3D[2] * y2 / (r2 * (r2 + z2)) + f * x2 / r3);

    JacGood(0, 2) = -parameters[0] * fd * v3D[0] / (r2 + z2);
    JacGood(1, 2) = -parameters[1] * fd * v3D[1] / (r2 + z2);

    return JacGood;
}

bool kannala_brandt8::reconstruct_with_two_views(const std::vector<cv::KeyPoint> &vKeys1,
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

    // Correct FishEye distortion
    auto vKeysUn1 = vKeys1, vKeysUn2 = vKeys2;
    std::vector<cv::Point2f>  vPts1(vKeys1.size()), vPts2(vKeys2.size());

    for (size_t i = 0; i < vKeys1.size(); i++)
    {
        vPts1[i] = vKeys1[i].pt;
    }
    for (size_t i = 0; i < vKeys2.size(); i++)
    {
        vPts2[i] = vKeys2[i].pt;
    }

    const auto D = cv::Mat(cv::Vec4f(parameters[4], parameters[5], parameters[6], parameters[7]));
    const cv::Mat R = cv::Mat::eye(3, 3, CV_32F);
    const auto K = this->to_k();
    cv::fisheye::undistortPoints(vPts1, vPts1, K, D, R, K);
    cv::fisheye::undistortPoints(vPts2, vPts2, K, D, R, K);

    for (size_t i = 0; i < vKeys1.size(); i++)
    {
        vKeysUn1[i].pt = vPts1[i];
    }
    for (size_t i = 0; i < vKeys2.size(); i++)
    {
        vKeysUn2[i].pt = vPts2[i];
    }

    return _two_view_reconstruction->reconstruct(vKeysUn1, vKeysUn2, vMatches12, T21, vP3D, vbTriangulated);
}

cv::Mat kannala_brandt8::to_k()
{
    auto K = cv::Mat(cv::Matx33f(parameters[0], 0.f, parameters[2], 0.f, parameters[1], parameters[3], 0.f, 0.f, 1.f));
    return K;
}
Eigen::Matrix3f kannala_brandt8::to_k_eigen()
{
    Eigen::Matrix3f K;
    K << parameters[0], 0.f, parameters[2], 0.f, parameters[1], parameters[3], 0.f, 0.f, 1.f;
    return K;
}

bool kannala_brandt8::epipolar_constrain(
    geometric_camera &pCamera2, const cv::KeyPoint &kp1, const cv::KeyPoint &kp2, const Eigen::Matrix3f &R12, const Eigen::Vector3f &t12, const float sigmaLevel, const float unc)
{
    Eigen::Vector3f p3D;
    return this->triangulate_matches(pCamera2, kp1, kp2, R12, t12, sigmaLevel, unc, p3D) > 0.0001f;
}

bool kannala_brandt8::match_and_triangulate(const cv::KeyPoint &kp1,
                                            const cv::KeyPoint &kp2,
                                            geometric_camera   &pOther,
                                            Sophus::SE3f       &Tcw1,
                                            Sophus::SE3f       &Tcw2,
                                            const float         sigmaLevel1,
                                            const float         sigmaLevel2,
                                            Eigen::Vector3f    &x3Dtriangulated)
{
    auto eigTcw1 = Tcw1.matrix3x4();
    Eigen::Matrix3f            Rcw1    = eigTcw1.block<3, 3>(0, 0);
    const Eigen::Matrix3f            Rwc1    = Rcw1.transpose();
    auto eigTcw2 = Tcw2.matrix3x4();
    Eigen::Matrix3f            Rcw2    = eigTcw2.block<3, 3>(0, 0);
    const Eigen::Matrix3f            Rwc2    = Rcw2.transpose();

    const auto ray1c = this->unproject(kp1.pt);
    const auto ray2c = pOther.unproject(kp2.pt);

    const Eigen::Vector3f r1(ray1c.x, ray1c.y, ray1c.z);
    const Eigen::Vector3f r2(ray2c.x, ray2c.y, ray2c.z);

    // Check parallax between rays
    const Eigen::Vector3f ray1 = Rwc1 * r1;
    const Eigen::Vector3f ray2 = Rwc2 * r2;

    const auto cosParallaxRays = ray1.dot(ray2) / (ray1.norm() * ray2.norm());

    // If parallax is lower than 0.9998, reject this match
    if (cosParallaxRays > 0.9998)
    {
        return false;
    }

    // Parallax is good, so we try to triangulate
    cv::Point2f p11, p22;

    p11.x = ray1c.x;
    p11.y = ray1c.y;

    p22.x = ray2c.x;
    p22.y = ray2c.y;

    Eigen::Vector3f x3D;

    triangulate(p11, p22, eigTcw1, eigTcw2, x3D);

    // Check triangulation in front of cameras
    const auto z1 = Rcw1.row(2).dot(x3D) + Tcw1.translation()(2);
    if (z1 <= 0)
    { // Point is not in front of the first camera
        return false;
    }

    const auto z2 = Rcw2.row(2).dot(x3D) + Tcw2.translation()(2);
    if (z2 <= 0)
    { // Point is not in front of the first camera
        return false;
    }

    // Check reprojection error in first keyframe
    //   -Transform point into camera reference system
    const Eigen::Vector3f x3D1 = Rcw1 * x3D + Tcw1.translation();
    auto uv1  = this->project(x3D1);

    const auto errX1 = uv1(0) - kp1.pt.x;
    const auto errY1 = uv1(1) - kp1.pt.y;

    if (errX1 * errX1 + errY1 * errY1 > 5.991 * sigmaLevel1)
    { // Reprojection error is high
        return false;
    }

    // Check reprojection error in second keyframe;
    //   -Transform point into camera reference system
    const Eigen::Vector3f x3D2 = Rcw2 * x3D + Tcw2.translation(); // avoid using q
    auto uv2  = pOther.project(x3D2);

    const auto errX2 = uv2(0) - kp2.pt.x;
    const auto errY2 = uv2(1) - kp2.pt.y;

    if (errX2 * errX2 + errY2 * errY2 > 5.991 * sigmaLevel2)
    { // Reprojection error is high
        return false;
    }

    // Since parallax is big enough and reprojection errors are low, this pair of points
    // can be considered as a match
    x3Dtriangulated = x3D;

    return true;
}

float kannala_brandt8::triangulate_matches(geometric_camera      &pCamera2,
                                           const cv::KeyPoint    &kp1,
                                           const cv::KeyPoint    &kp2,
                                           const Eigen::Matrix3f &R12,
                                           const Eigen::Vector3f &t12,
                                           const float            sigmaLevel,
                                           const float            unc,
                                           Eigen::Vector3f       &p3D)
{

    auto r1 = this->unproject_eigen(kp1.pt);
    auto r2 = pCamera2.unproject_eigen(kp2.pt);

    // Check parallax
    const Eigen::Vector3f r21 = R12 * r2;

    const auto cosParallaxRays = r1.dot(r21) / (r1.norm() * r21.norm());

    if (cosParallaxRays > 0.9998)
    {
        return -1;
    }

    // Parallax is good, so we try to triangulate
    cv::Point2f p11, p22;

    p11.x = r1[0];
    p11.y = r1[1];

    p22.x = r2[0];
    p22.y = r2[1];

    Eigen::Vector3f            x3D;
    Eigen::Matrix<float, 3, 4> Tcw1;
    Tcw1 << Eigen::Matrix3f::Identity(), Eigen::Vector3f::Zero();

    Eigen::Matrix<float, 3, 4> Tcw2;

    Eigen::Matrix3f R21 = R12.transpose();
    Tcw2 << R21, -R21 * t12;

    triangulate(p11, p22, Tcw1, Tcw2, x3D);

    const auto z1 = x3D(2);
    if (z1 <= 0)
    {
        return -2;
    }

    const auto z2 = R21.row(2).dot(x3D) + Tcw2(2, 3);
    if (z2 <= 0)
    {
        return -3;
    }

    // Check reprojection error
    auto uv1 = this->project(x3D);

    const auto errX1 = uv1(0) - kp1.pt.x;
    const auto errY1 = uv1(1) - kp1.pt.y;

    if (errX1 * errX1 + errY1 * errY1 > 5.991 * sigmaLevel)
    { // Reprojection error is high
        return -4;
    }

    const Eigen::Vector3f x3D2 = R21 * x3D + Tcw2.col(3);
    auto uv2  = pCamera2.project(x3D2);

    const auto errX2 = uv2(0) - kp2.pt.x;
    const auto errY2 = uv2(1) - kp2.pt.y;

    if (errX2 * errX2 + errY2 * errY2 > 5.991 * unc)
    { // Reprojection error is high
        return -5;
    }

    p3D = x3D;

    return z1;
}

std::ostream &operator<<(std::ostream &os, const kannala_brandt8 &kb)
{
    os << kb.parameters[0] << " " << kb.parameters[1] << " " << kb.parameters[2] << " " << kb.parameters[3] << " " << kb.parameters[4] << " " << kb.parameters[5] << " " << kb.parameters[6]
       << " " << kb.parameters[7];
    return os;
}

std::istream &operator>>(std::istream &is, kannala_brandt8 &kb)
{
    float nextParam;
    for (size_t i = 0; i < 8; i++)
    {
        assert(is.good()); // Make sure the input stream is good
        is >> nextParam;
        kb.parameters[i] = nextParam;
    }
    return is;
}

void kannala_brandt8::triangulate(const cv::Point2f &p1, const cv::Point2f &p2, const Eigen::Matrix<float, 3, 4> &Tcw1, const Eigen::Matrix<float, 3, 4> &Tcw2, Eigen::Vector3f &x3D)
{
    Eigen::Matrix<float, 4, 4> A;
    A.row(0) = p1.x * Tcw1.row(2) - Tcw1.row(0);
    A.row(1) = p1.y * Tcw1.row(2) - Tcw1.row(1);
    A.row(2) = p2.x * Tcw2.row(2) - Tcw2.row(0);
    A.row(3) = p2.y * Tcw2.row(2) - Tcw2.row(1);

    const Eigen::JacobiSVD<Eigen::Matrix4f> svd(A, Eigen::ComputeFullV);
    Eigen::Vector4f                   x3Dh = svd.matrixV().col(3);
    x3D                                    = x3Dh.head(3) / x3Dh(3);
}

bool kannala_brandt8::is_equal(geometric_camera &pCam) const
{
    if (pCam.get_type() != geometric_camera::cam_fisheye)
    {
        return false;
    }

    const auto &pKBCam = static_cast<kannala_brandt8 &>(pCam);

    if (abs(_precision - pKBCam.get_precision()) > 1e-6)
    {
        return false;
    }

    if (size() != pKBCam.size())
    {
        return false;
    }

    auto is_same_camera = true;
    for (size_t i = 0; i < size(); ++i)
    {
        if (abs(parameters[i] - pKBCam.get_parameter(i)) > 1e-6)
        {
            is_same_camera = false;
            break;
        }
    }
    return is_same_camera;
}

} // namespace zenslam
