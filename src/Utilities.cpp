#include "../headers/Utilities.hpp"

Tensor<double> axisAngle2RotMatrix(const Tensor<double>& axis_angle)
{
    if(axis_angle.shape() != std::vector{3}) throw std::invalid_argument("Expected an axis angle vector of size (3) but got [" + axis_angle.shapeStr() + "]");

    // Get angle by extracting the magnitude of the vector
    double ang = 0;
    for(std::size_t i=0; i<axis_angle.size(); i++)
    {
        ang += std::pow(axis_angle[i].value(),2);
    }
    ang = std::sqrt(ang);

    std::vector<double> rot_mat_values(3*3);

    // Use the identity for angles small enough to basically be 0
    if(ang < 1e-10) 
    {
        return identity<double>(3);
    }
    // Use an infinitesimal rotation matrix approximation for small angles
    if(ang < 1e-4) 
    {
        double x = axis_angle[0].value();
        double y = axis_angle[1].value();
        double z = axis_angle[2].value();

        rot_mat_values = 
        {
            1, -z, y,
            z, 1, -x,
            -y, x, 1
        };
    }
    else
    {
        // Normalize
        Tensor<double> norm_axis_angle = axis_angle / ang;

        double cos = std::cos(ang);
        double sin = std::sin(ang);

        // use half-angle formula instead of 1-cos to improve handling of small angles
        double min_cos = 2*std::sin(ang/2)*std::sin(ang/2);

        double x = norm_axis_angle[0].value();
        double y = norm_axis_angle[1].value();
        double z = norm_axis_angle[2].value();

        rot_mat_values =
        {
            cos+x*x*min_cos,     y*x*min_cos-z*sin,    z*x*min_cos+y*sin,  
            x*y*min_cos+z*sin,   cos+y*y*min_cos,      z*y*min_cos-x*sin,
            x*z*min_cos-y*sin,   y*z*min_cos+x*sin,    cos+z*z*min_cos
        };
    }
    
    return Tensor<double>(rot_mat_values, std::vector{3,3});
};

Tensor<double> eulerAngHelper(double angle, char axis)
{
    std::vector<double> mat_values;
    double cos = std::cos(angle);
    double sin = std::sin(angle);
    
    switch(axis)
    {
        case 'X':
        {
            mat_values = 
            {
                1,      0,      0,
                0,      cos,    -sin,
                0,      sin,    cos
            };
            break;
        }
        case 'Y':
        {
            mat_values = 
            {
                cos,    0,      sin,
                0,      1,      0,
                -sin,    0,      cos
            };
            break;
        }
        case 'Z':
        {
            mat_values = 
            {
                cos,     -sin,    0,
                sin,    cos,    0,
                0,       0,      1
            };
            break;
        }
        default: throw std::invalid_argument("Invalid character [" + std::string(1,axis) + "] in euler angle helper");
    }
    return Tensor<double>(mat_values, std::vector{3,3});
}

Tensor<double> eulerAng2RotMatrix(const Tensor<double>& euler_angles, std::string convention)
{
    if(convention.length() != 3) throw std::invalid_argument("Must list three axes for euler angle convention");
    else if(euler_angles.size() != 3) throw std::invalid_argument("Expected 3 euler angles but got " + std::to_string(euler_angles.size()));
    else if(euler_angles.shape() != std::vector{3}) throw std::invalid_argument("Expected a tensor of euler angles of rank 1 dimension 3 but got " + euler_angles.shapeStr());

    std::vector<Tensor<double>> rot_matrices;
    for(std::size_t i=0; i<convention.length(); i++)
    {
        char c = std::toupper(convention[i]);
        if(c < 'X' || c > 'Z') throw std::invalid_argument("Invalid character [" + std::string(1,c) + "] in euler angle convention");
        else rot_matrices.push_back(eulerAngHelper(euler_angles[i].value(), c));
    }

    std::vector<std::reference_wrapper<const Tensor<double>>> tensor_refs;
    for (const auto& mat : rot_matrices) {
        tensor_refs.push_back(std::cref(mat));
    }
    return einsum<double>("ij,jk,kl->il", tensor_refs);
}

// Helper function to find perpendicular vector
inline Tensor<double> findPerpendicularVector(const Tensor<double>& rot_axis) {
    // Find a vector perpendicular to rot_axis
    Tensor<double> perp({3});
    if (std::abs(rot_axis[0].value()) < std::abs(rot_axis[1].value()) && 
        std::abs(rot_axis[0].value()) < std::abs(rot_axis[2].value())) {
        // x is smallest
        perp = Tensor<double>({1, 0, 0}, {3});
    } else if (std::abs(rot_axis[1].value()) < std::abs(rot_axis[2].value())) {
        // y is smallest
        perp = Tensor<double>({0, 1, 0}, {3});
    } else {
        // z is smallest
        perp = Tensor<double>({0, 0, 1}, {3});
    }
    return perp;
}

// Find a rotation matrix that rotates v1 to v2
Tensor<double> rotMatrixFromVectors(Tensor<double>& v1, Tensor<double>& v2)
{
    if(v1.size() != 3 || v2.size() != 3) 
        throw std::invalid_argument("Expected vectors of size 3");
    
    double v1_mag = v1.norm();
    double v2_mag = v2.norm();
    
    if (v1_mag < 1e-10 || v2_mag < 1e-10)
        return identity<double>(3);
    
    Tensor<double> v1_norm = v1 / v1_mag;
    Tensor<double> v2_norm = v2 / v2_mag;
    
    // Find rotation axis
    Tensor<double> rot_axis = cross(v1_norm, v2_norm);
    double sin = rot_axis.norm();  // sine of angle
    
    // Compute dot product of normalized vectors
    double cos = dot(v1_norm, v2_norm);  // cosine of angle
    
    // Handle parallel vectors
    if(sin < 1e-10) {
        if(cos > 0)
            return identity<double>(3);
        else {
            // Anti-parallel vectors - rotate 180° around perpendicular axis
            Tensor<double> perp = findPerpendicularVector(v1_norm);
            return axisAngle2RotMatrix(perp * M_PI);
        }
    }
    
    // Build skew-symmetric matrix directly (Rodrigues formula)
    Tensor<double> I = identity<double>(3);
    std::vector<double> vx_values = {
        0,                      -rot_axis[2].value(),   rot_axis[1].value(),
        rot_axis[2].value(),    0,                      -rot_axis[0].value(),
        -rot_axis[1].value(),   rot_axis[0].value(),    0
    };
    Tensor<double> vx(vx_values, {3, 3});
    
    // Compute rotation matrix using Rodrigues' formula
    // R = I + sin(θ)*K + (1-cos(θ))*K^2
    Tensor<double> vx2 = einsum<double>("ij,jk->ik", 
    {
        std::cref(vx), 
        std::cref(vx)
    });
    Tensor<double> term1 = vx;
    Tensor<double> term2 = vx2 * ((1.0 - cos)/(sin*sin));
    
    Tensor<double> R = I + term1 + term2;
    return R;
}