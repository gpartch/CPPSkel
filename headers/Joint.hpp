#ifndef JOINT_HPP
#define JOINT_HPP

#include <variant>

#include "Tensor.hpp"
#include "Utilities.hpp"

class Joint
{
    public:
        virtual ~Joint() = default;
        virtual std::size_t degsOfFreedom() const = 0;
        virtual Tensor<double> pose2RotMatrix(const Tensor<double>& pose) const = 0;
};

// Perform a rotation around custom axes w/ multiple degrees of freedom
class CustomJoint : public Joint
{
    public:
        CustomJoint(Tensor<double> _axes, Tensor<double> _axis_flip) : axes(_axes), axis_flip(_axis_flip)
        {
            num_dof = _axis_flip.size();
        }

        Tensor<double> pose2RotMatrix(const Tensor<double>& pose) const override
        {
            Tensor<double> rot_matrix = identity<double>(3);

            // For each degree of freedom, create an axis-angle representation of the rotation
            // By multiplying the axis, the magnitude of the respective pose parameter, and a 1/-1 indicator of whether or not to invert that axis
            for(std::size_t i=0; i<num_dof; i++)
            {
                Tensor<double> axis_n = axes[i].normalize();
                double pose_val = pose.slice(std::to_string(i) + ":" + std::to_string(i+1)).value() * axis_flip[i].value();
                Tensor<double> axis_angle = axis_n * pose_val;
                Tensor<double> rot_matrix_i = axisAngle2RotMatrix(axis_angle);

                rot_matrix = einsum<double>("ij,jk->ik",
                {
                    std::cref(rot_matrix_i),
                    std::cref(rot_matrix)
                });
            }
            return rot_matrix;
        }

        std::size_t degsOfFreedom() const override
        {
            return num_dof;
        }
    private:
        Tensor<double> axes;         // axes around which to rotate for each degree of freedom
        Tensor<double> axis_flip;    // whether or not to flip each axis
        std::size_t num_dof;         // number of degrees of freedom
};

class WalkerKnee : public Joint 
{
    public:
        WalkerKnee()
        {
            num_dof = 1;
        }

        // Knee joint is just a generic rotation around z axis
        Tensor<double> pose2RotMatrix(const Tensor<double>& pose) const override
        {
            if(pose.size() != num_dof) throw std::invalid_argument("Expected " + std::to_string(num_dof) + " pose parameters for custom joint but got " + std::to_string(pose.size()));
            else if(pose.shape().size() != 1) throw std::invalid_argument("Expected a pose tensor of rank 1 for custom joint but got " + pose.shapeStr());

            Tensor<double> axis_angle(std::vector<int>{3});
            axis_angle[2] = -pose.value();
            Tensor<double> rot_matrix = axisAngle2RotMatrix(axis_angle);
            return rot_matrix;
        }

        std::size_t degsOfFreedom() const override
        {
            return num_dof;
        }
    private:
        std::size_t num_dof;  // number of degrees of freedom
};

// Rotation relative to a parent orientation about a single axis
class PinJoint : public Joint 
{
    public:
        PinJoint(Tensor<double> _parent_frame_orientation) : parent_frame_orientation(_parent_frame_orientation)
        {
            num_dof = 1;
        }

        Tensor<double> pose2RotMatrix(const Tensor<double>& pose) const override
        {
            if(pose.size() != num_dof) throw std::invalid_argument("Expected " + std::to_string(num_dof) + " pose parameters for pin joint but got " + std::to_string(pose.size()));
            else if(pose.shape().size() != 1) throw std::invalid_argument("Expected a pose tensor of rank 1 for pin joint but got " + pose.shapeStr());

            Tensor<double> parent_axis_rot = eulerAng2RotMatrix(parent_frame_orientation, "XYZ");

            // All pin joints (foot joints) point along z axis adjusted for parent frame orientation
            Tensor<double> z_axis(std::vector<double>{0,0,1},std::vector<int>{3});
            Tensor<double> axis = einsum<double>("ij,j->i",
            {
                std::cref(parent_axis_rot), 
                std::cref(z_axis)
            }).normalize();

            Tensor<double> axis_angle = axis * pose.slice("0:1").value();
            Tensor<double> rot_matrix = axisAngle2RotMatrix(axis_angle);

            return rot_matrix;
        }

        std::size_t degsOfFreedom() const override
        {
            return num_dof;
        }
    private:
        Tensor<double> parent_frame_orientation;
        std::size_t num_dof; // number of degrees of freedom
};

class ConstCurveJoint : public CustomJoint
{
    public:
        ConstCurveJoint(Tensor<double> _axes, Tensor<double> _axis_flip) : CustomJoint(_axes, _axis_flip) {};
};

class EllipsoidJoint : public CustomJoint
{
    public:
        EllipsoidJoint(Tensor<double> _axes, Tensor<double> _axis_flip) : CustomJoint(_axes, _axis_flip) {};
};

inline Tensor<double> scapula(double ang_abduct, double ang_elev, double thorax_width, double throax_height, double sign)
{
    double rad_x = thorax_width/ 4*std::cos(-sign*ang_elev-(double)M_PI/4);
    double rad_y = thorax_width/4;
    double rad_z = throax_height/2;

    return Tensor<double>(std::vector<double>{
        sign * rad_x * std::cos(-ang_abduct*sign),
        -rad_z * std::sin(-ang_elev*sign-(double)M_PI/4),
        -sign * rad_y * std::sin(ang_abduct)
    }, {3});
}

// Trace a curve with constant curvature w/ arc length len, position pos (0-1), and curvature angle in radians ang
inline Tensor<double>spineCurve1D(double ang, double pos, double len)
{
    double x = 0;
    double y = 0;

    // Use a taylor series approximation for small values
    if(ang < 1e-5)
    {
        x = len * pos*pos * ang/2;
        y = len * pos * (1 - pos*pos*pos/6 * ang*ang);
    }
    else
    {
        double radius = len / ang;
        x = radius * (1 - std::cos(pos*ang));
        y = radius * std::sin(pos*ang); 
    }

    return Tensor<double>({x,y},{2});
}

inline Tensor<double> spineCurve3D(double ang_x, double ang_y, double pos, double len)
{
    // Extension curve (forward/backward spine movement)
    Tensor<double> extension = spineCurve1D(ang_x, pos, len);

    // Bending curve (side-to-side spine movement)
    Tensor<double> bending = spineCurve1D(ang_y, pos, len);

    return Tensor<double>(std::vector<double>{
        -extension[0].value() + 0,
        extension[1].value() + bending[1].value(),
        0 - bending[0].value()
    }, std::vector<int>{3});
}

#endif