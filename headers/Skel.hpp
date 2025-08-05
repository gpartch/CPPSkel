#ifndef SKEL_HPP
#define SKEL_HPP

#include <QObject>

#include <memory>

#include "Tensor.hpp"
#include "SkelParser.hpp"
#include "Joint.hpp"

typedef std::vector<double> fv;
typedef std::vector<int> iv;
typedef std::vector<Tensor<double>> tfv;

class Skel : public QObject
{
    Q_OBJECT
    public:
        Skel(std::string m_data_file, std::string f_data_file, char gender, QObject* parent = nullptr);

        const Tensor<double>& skinVertices();
        const Tensor<int>& skinElements();

        const Tensor<double>& skeletonVertices();
        const Tensor<int>& skeletonElements();

        int getNumShapeParams() {return NUM_SHAPE_PARAMS;}
        std::pair<double, double> getPoseLimits(const std::string& pname)
        {
            auto ploc = pose_limits.find(pname);
            if(ploc != pose_limits.end()) return pose_limits.at(pname);
            else return std::pair<double, double>(-(double)M_PI/2, (double)M_PI/2);
        }
        double getPoseValue(int idx)
        {
            if(idx < 0 || idx >= NUM_POSE_PARAMS) throw std::invalid_argument("Invalid pose parameter index passed to getPoseValue: " + std::to_string(idx));
            return (*pose)[idx].value();
            std::cout << "getPoseValue(" << idx << ") called\n";
        }

        void forward();
        Tensor<double> poseParams2Rot();
        Tensor<double> computeBoneOrientation(Tensor<double>& j_obj_space);
        Tensor<double> computeBoneScale(Tensor<double>& j_rel_pos, Tensor<double>& v_shaped);


    private:
        void setData(char _gender);
        char gender;
        SkelParser male;
        SkelParser female;

        SkelParser* data = nullptr;

        // File contents
        std::shared_ptr<Tensor<double>>                 J_regressor;            // NOT USED - (24,6890) - Same as J_regressor_osim but for regressing smpl joints (not anatomically accurate!)
        std::shared_ptr<Tensor<double>>                 J_regressor_osim;       //            (24,6890) - Contains weights for all mesh vertices that define where a particular joint is located (for anatomically acurrate opensim-style joints)
        std::shared_ptr<Tensor<double>>                 apose_rel_transfo;      //            (24,4,4) - 4x4 Transformation matrices relative to the parent joint to go from unposed joint positions to a-pose
        std::shared_ptr<Tensor<double>>                 apose_transfo;          // NOT USED - (24,4,4) - 4x4 Transformation matrices in global coordinates (not relative to parent) to go from unposed joint positions to a-pose
        std::shared_ptr<std::vector<std::string>>       bone_names; 
        std::shared_ptr<Tensor<int>>                    bone_verts_indices;     // NOT USED - (24,2) - Ranges for which vertices belong to which bones
        std::shared_ptr<std::vector<std::string>>       joints_name;
        std::shared_ptr<Tensor<int>>                    osim_kintree_table;     //            (2,24) - Defines parent-child joint relationships - first row is parent, second is child
        std::shared_ptr<Tensor<double>>                 parameter_mapping;      // NOT USED - (63) - Unsure, but I assume this is a mapping from skel pose parameters to smpl pose parameters
        std::shared_ptr<Tensor<double>>                 per_joint_rot;          //            (24,3,3) - Rotation matrices to go from unposed bone vectors to t-posed
        std::shared_ptr<std::vector<std::string>>       pose_params_name;
        std::shared_ptr<Tensor<double>>                 posedirs;               //            (6890,3,207) - Smpl shape corrective blendshapes to account for pose deformations
        std::shared_ptr<Tensor<double>>                 shapedirs;              //            (6890,3,300) - Smpl shape corrective blendshapes to account for betas/ body shape deformations (S-vectors)
        std::shared_ptr<Tensor<int>>                    skel_template_f;        //            (126665,3) - Skeleton template faces
        std::shared_ptr<Tensor<double>>                 skel_template_v;        //            male(247252,3) | female(115010,3) - Skeleton template vertices
        std::shared_ptr<Tensor<double>>                 skel_weights;           //            male(247252,24) | female(115010,24) - Skeleton blend skinning weights; for each vertex, the influence of a certain joint 
        std::shared_ptr<Tensor<double>>                 skel_weights_rigid;     //            male(247252,24) | female(115010,24) - Rigid skeleton blend skinning weights where each vertex is 100% influenced by a single joint
        std::shared_ptr<Tensor<int>>                    skin_template_f;        //            (13776,3) - Skin faces
        std::shared_ptr<Tensor<double>>                 skin_template_v;        //            (6890,3) - Skin vertices
        std::shared_ptr<Tensor<double>>                 skin_weights;           //            (6890,24) - Skin blend skinning weights
        std::shared_ptr<Tensor<double>>                 smpl_weights;           // NOT USED - (6890,24) - Smpl skin blend skinning weights
        std::shared_ptr<Tensor<double>>                 tpose_transfo;          // NOT USED - (24,4,4) - Probably an alternative version of per_joint_rot
        std::shared_ptr<Tensor<int>>                    vert_sym_idxs;          // NOT USED - (6890) - Unsure but I assume this is the symmetric vertices across the left-to-right plane of the body
        std::shared_ptr<Tensor<double>>                 weights_prior;          // NOT USED - (6890,24) - Presumably an alternative version of the skin blend-skinning weights

        // Joint names
        std::vector<std::string> skel_joints_name;

        // Pose parameter names
        std::vector<std::string> pose_param_names;

        // Limits for each joint
        std::unordered_map<std::string, std::pair<double, double>> pose_limits;

        // For each joint of SKEL, one corresponding joint of SMPL is defined
        // Note that there is not a 1 to 1 correspondance, especially for the arm supination and ankle.
        // This correspondance is used to leverage the pose dependant blend shapes from SMPL
        std::vector<std::size_t> smpl_joint_corresp;

        /*
        Most bone meshes are scaled given the limb lengths
        For some bones, they need to be scaled with the skin. 
        Given a bone index, for each dimension we give vertex indices to use for scaling
        The template bones fit in the template SMPL mesh. So we compare the
        vertices distance for the shaped mesh with the vertices distances of the template
        The dimensions represent the different axis:
        Note that he bones are scaled in the unposed bone space, which is different than SMPL posed space
        0 : front back
        1 : up down
        2 : left right

        (joint index, scaling dimention in bone space, scaling dimension in SMPL space)
        */
        std::vector<std::pair<std::vector<std::size_t>, std::vector<std::size_t>>> scaling_keypoints;

        std::vector<int> child_array;
        std::vector<int> parent_array;
        std::vector<std::unique_ptr<Joint>>joints;

        // Model parameters
        const int NUM_POSE_PARAMS = 46;
        const int NUM_SHAPE_PARAMS = 10;
        const int NUM_JOINTS = 24;
        // const int NUM_TRANS_PARAMS = 3;
        std::shared_ptr<Tensor<double>> pose; // Pose parameters
        std::shared_ptr<Tensor<double>> shape; // Shape parameters
        std::shared_ptr<Tensor<double>> trans; // Global translation

        // Calculated model data
        std::shared_ptr<Tensor<double>> skin_v;
        std::shared_ptr<Tensor<int>> skin_f;
        std::shared_ptr<Tensor<double>> skeleton_v;
        std::shared_ptr<Tensor<int>> skeleton_f;

    public slots:
        void changeGender(int _gender);
        void changePoseParam(std::size_t idx, double value);
        void changeShapeParam(std::size_t idx, double value);

    signals:
        void parametersChanged();
};

#endif