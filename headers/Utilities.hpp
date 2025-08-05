#ifndef UTILITIES_HPP
#define UTILITIES_HPP

#include "Tensor.hpp"

Tensor<double> axisAngle2RotMatrix(const Tensor<double>& axis_angle);

Tensor<double> eulerAngHelper(double angle, char axis);

Tensor<double> eulerAng2RotMatrix(const Tensor<double>& euler_angles, std::string convention);

Tensor<double> rotMatrixFromVectors(Tensor<double>& v1, Tensor<double>& v2);

Tensor<double> findPerpendicularVector(const Tensor<double>& v);

#endif